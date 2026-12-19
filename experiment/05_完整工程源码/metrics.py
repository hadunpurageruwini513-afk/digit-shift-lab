"""Pure NumPy, no disk I/O. All rates are fractions, not percentages."""
import numpy as np

_CLASSES = 10
_BINS = 15
_NLL_FLOOR = 1e-15


def _unit_array(data):
    x = np.asarray(data)
    if x.dtype.kind not in "buif" or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected real finite values in [0,1].")
    return x.astype(np.float64, copy=False)


def _ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def classification(y, prob):
    """Fixed classes 0..9. Precision and recall are macro averages, with 0/0 = 0.

    Rows of the confusion matrix are true labels. Probabilities must sum to
    one within 1e-6 and are not renormalized. Boolean one-hot probabilities
    are accepted, but labels must be integers. For normalized inputs, Brier
    sums over ten classes (range 0..2). Top-label ECE uses 15 bins. Natural
    log loss uses a floor of 1e-15 for the true-class probability. Ties are predicted as the lowest-index maximum.
    """
    y = np.asarray(y)
    p = _unit_array(prob)
    if y.ndim != 1 or y.dtype.kind not in "iu" or y.size == 0 or np.any((y < 0) | (y >= _CLASSES)):
        raise ValueError("Expected nonempty 1-D integer labels in 0..9.")
    n = len(y)
    if p.shape != (n, _CLASSES) or np.any(np.abs(p.sum(axis=1) - 1) > 1e-6):
        raise ValueError("Expected a normalized [N,10] probability matrix.")
    pred = p.argmax(axis=1)
    correct = pred == y
    conf = p.max(axis=1)
    cm = np.zeros((_CLASSES, _CLASSES), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    hits, support, predicted = cm.diagonal(), cm.sum(axis=1), cm.sum(axis=0)
    precision = _ratio(hits, predicted)
    recall = _ratio(hits, support)
    f1 = _ratio(2 * hits, predicted + support)
    by_class = [
        dict(label=k, support=int(support[k]), predicted=int(predicted[k]),
             correct=int(hits[k]), errors=int(support[k] - hits[k]),
             precision=float(precision[k]), recall=float(recall[k]), f1=float(f1[k]))
        for k in range(_CLASSES)
    ]

    # Equal-width top-label ECE. Internal boundaries belong to the upper bin.
    edges = np.arange(_BINS + 1) / _BINS
    index = np.searchsorted(edges[1:-1], conf, side="right")
    counts = np.bincount(index, minlength=_BINS)
    hits_by_bin = np.bincount(index, weights=correct, minlength=_BINS)
    conf_by_bin = np.bincount(index, weights=conf, minlength=_BINS)
    calibration = [
        dict(low=float(edges[i]), high=float(edges[i+1]), count=int(count),
             accuracy=float(hits_by_bin[i] / count) if count else None,
             confidence=float(conf_by_bin[i] / count) if count else None)
        for i, count in enumerate(counts)
    ]
    true_p = p[np.arange(n), y]
    errors = p.copy()
    errors[np.arange(n), y] -= 1
    return dict(
        n_samples=n, accuracy=float(correct.mean()), error_rate=float((~correct).mean()),
        precision=float(precision.mean()), recall=float(recall.mean()), macro_f1=float(f1.mean()),
        weighted_f1=float(f1 @ support / n), confidence=float(conf.mean()),
        nll=float(-np.log(np.maximum(true_p, _NLL_FLOOR)).mean()),
        nll_clipped=int((true_p < _NLL_FLOOR).sum()),
        brier=float(np.square(errors).sum(axis=1).mean()),
        ece=float(np.abs(hits_by_bin - conf_by_bin).sum() / n),
        calibration=calibration, per_class=by_class, confusion_matrix=cm.tolist())


_MAX_INDEX_BLOCK = 1_000_000


def _validate_axis(pair, n, name):
    if pair is None:
        return
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"Pass a pair of key sequences for {name}.")
    ordered = []
    for keys in pair:
        keys = np.asarray(keys, dtype=object)
        if keys.shape != (n,) or any(
                isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer, str))
                or (isinstance(k, str) and not k.strip()) for k in keys):
            raise ValueError(f"Invalid {name}. Expected {n} integer or string keys.")
        if len({isinstance(k, str) for k in keys}) != 1:
            raise ValueError(f"Do not mix integer and string keys within {name}.")
        ordered.append([str(k) if isinstance(k, str) else int(k) for k in keys])
        if len(set(ordered[-1])) != n:
            raise ValueError(f"Repeated {name}.")
    if ordered[0] != ordered[1]:
        raise ValueError(f"Mismatched {name} order.")


def paired(a, b, *, ids=None, seeds=None):
    """Compare ordered [5,N] arrays of per-seed per-sample mean correctness.

    Average repeated conditions per original ID beforehand. Optionally pass
    ids=(a_ids, b_ids), seeds=(a_seeds, b_seeds) to verify exact alignment.
    Each axis uses distinct integers or distinct nonempty string IDs.
    Otherwise the caller guarantees ordering and uniqueness. NumPy >=1.22. The percentile
    interval is conditional on these trained models and this set of conditions.
    """
    x, y = _unit_array(a), _unit_array(b)
    if x.shape != y.shape or x.ndim != 2 or x.shape[0] != 5 or x.shape[1] < 2:
        raise ValueError("Both matrices must have shape [5,N], N >= 2.")
    n = x.shape[1]
    _validate_axis(ids, n, "sample IDs")
    _validate_axis(seeds, 5, "seeds")
    delta = x - y
    seed_delta = delta.mean(axis=1)
    sample_delta = delta.mean(axis=0)

    # One draw samples whole columns from both matrices, never individual cells.
    draws, random_seed = 10_000, 20261215
    generator = np.random.Generator(np.random.PCG64(random_seed))
    boot = np.empty(draws)
    chunk = max(1, min(256, _MAX_INDEX_BLOCK // n))
    for start in range(0, draws, chunk):
        block = boot[start:start + chunk]
        indices = generator.integers(n, size=(block.size, n))
        block[:] = sample_delta[indices].mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975], method="linear")
    return dict(difference=float(seed_delta.mean()), seed_differences=seed_delta.tolist(),
                seed_sd=float(seed_delta.std(ddof=1)), ci95=[float(lo), float(hi)],
                n_samples=n, n_seeds=5, bootstrap_draws=draws, bootstrap_seed=random_seed,
                bootstrap_unit="sample_id", ids_checked=ids is not None, seeds_checked=seeds is not None)
