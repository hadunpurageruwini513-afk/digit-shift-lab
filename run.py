"""Offline result audit, model replay and isolated reproduction."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiment"
SRC, MODELS, LOGS, VAL, TEST = [next(EXP.glob(f"{i:02}_*")) for i in range(5, 10)]
sys.path.insert(0, str(SRC))
from metrics import paired

VIEWS = ["clean", "left", "right", "up", "down"]
DOMAINS = ["validation", "history", "external"]


def read(path):
    return json.loads(path.read_bytes())


def check_manifest():
    lock = read(MODELS / "lock.json")
    for folder, files in [(EXP, read(MODELS / "pretrain.json")),
                          (EXP, lock["files"]), (MODELS, lock["weights"])]:
        for name, digest in files.items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {name}")
    cfg = read(SRC / "configs/main.json")
    names = {f"{g}_{s}.pt" for g in cfg["groups"] for s in cfg["seeds"]}
    if set(lock["weights"]) != names or lock["status"] != "frozen":
        raise ValueError("Incomplete checkpoint grid")
    return cfg


def expected_ids(domain):
    if domain == "external":
        return np.arange(10000)
    part = "val" if domain == "validation" else "test"
    with (SRC / "data/split.csv").open(encoding="utf8") as fp:
        return np.array([int(r["id"]) for r in csv.DictReader(fp) if r["part"] == part])


def load_hits(domain, cfg):
    with np.load(ROOT / "results" / f"{domain}.npz", allow_pickle=False) as z:
        ids, h = z["ids"], z["hit"]
        np.testing.assert_array_equal(ids, expected_ids(domain))
        for key, seq in [("groups", cfg["groups"]), ("seeds", cfg["seeds"]), ("views", VIEWS)]:
            np.testing.assert_array_equal(z[key], seq)
        if h.dtype != bool or h.shape != (10, 5, 5, len(ids)):
            raise ValueError("Expected Boolean [model, seed, view, image]")
        return ids, dict(zip(cfg["groups"], h))


def audit(cfg):
    seeds = cfg["seeds"]
    scores = {}
    for domain in DOMAINS:
        ids, hits = load_hits(domain, cfg)
        saved = (read(VAL / "validation.json")["standard"] if domain == "validation"
                 else read(TEST / f"{domain}.json"))
        scores[domain] = {}
        for group, h in hits.items():
            ref = saved["groups"][group]
            per_seed = h.mean((1, 2))
            for key, value in [("S", h.mean()), ("sd", per_seed.std(ddof=1)),
                               ("views", h.mean((0, 2))), ("by_seed", per_seed)]:
                np.testing.assert_allclose(value, ref[key], atol=1e-12, rtol=0)
            scores[domain][group] = 100 * h.mean()

        # Keep every view and training seed of one source image in the same draw.
        for key in ("S", "clean"):
            a, b = (hits[g] for g in ("AB", "T"))
            x, y = (a.mean(1), b.mean(1)) if key == "S" else (a[:, 0], b[:, 0])
            pair = paired(x, y, ids=(ids, ids), seeds=(seeds, seeds))
            for field in ["difference", "seed_differences", "seed_sd", "ci95"]:
                np.testing.assert_allclose(pair[field], saved[key][field], atol=1e-12, rtol=0)
            if key == "S":
                lo, hi = np.array(pair["ci95"]) * 100
                print(f"{domain:>10}  AB - T = {100*pair['difference']:+.4f} pp"
                      f"   ID bootstrap 95% CI [{lo:.4f}, {hi:.4f}]")
    print("Five-view accuracy (%)   validation    history   external")
    for group in cfg["groups"]:
        print(f"{group:>23} " + "".join(f"{scores[d][group]:11.4f}" for d in DOMAINS))
    print("PASS: checkpoint hashes, all group scores, AB - T and clean intervals.")


def replay(cfg, device, external):
    from train import configure, load, build, validate, five, uci
    import dataset
    from evaluate import predict

    configure(device)
    domains = [("validation", "val"), ("history", "test")]
    if external:
        domains.append(("external", None))
    for domain, part in domains:
        ids, hits = load_hits(domain, cfg)
        x, labels, current_ids = uci(part) if part else dataset.external(MODELS / "lock.json")
        np.testing.assert_array_equal(ids, current_ids)
        views = {k: v.to(device) for k, v in five(x).items()}
        labels = labels.to(device)
        changed = total = 0
        for group, target in hits.items():
            model = build(group).to(device)
            for idx, seed in enumerate(cfg["seeds"]):
                model.load_state_dict(load(MODELS / f"{group}_{seed}.pt"))
                if part:
                    _, actual = validate(model, views, labels)
                else:
                    # Preserve the external evaluator's batch size and precision.
                    actual = np.stack([predict(model, v, device).argmax(-1)
                                       for v in views.values()]) == labels.cpu().numpy()
                changed += np.count_nonzero(actual != target[idx])
                total += actual.size
        print(f"{domain} | {device} | {changed}/{total} correctness flags differ")
        if changed:
            raise RuntimeError("Replay differs from the archived run. Check precision and platform.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["verify", "replay", "test", "train"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--external", action="store_true", help="Replay MNIST too (downloads test data)")
    p.add_argument("--out", type=Path, help="New directory for tests or training")
    p.add_argument("--figures", action="store_true", help="Training only. Requires a Chinese font.")
    args = p.parse_args()
    cfg = check_manifest()
    if args.task == "verify":
        audit(cfg)
    elif args.task == "replay":
        replay(cfg, args.device, args.external)
    else:
        dest = args.out or ROOT / "runs" / args.task
        if dest.exists():
            p.error(f"{dest} already exists. Choose a new path with --out.")
        cmd = [sys.executable, "-X", "utf8", str(SRC / "reproduce.py"), str(dest),
               "--device", args.device]
        if args.task == "test":
            cmd.append("--tests-only")
        if not args.figures:
            cmd.append("--no-figures")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
