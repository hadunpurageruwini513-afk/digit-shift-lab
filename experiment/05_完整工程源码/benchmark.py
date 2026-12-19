"""Reproducible CPU/CUDA inference measurements on synthetic inputs."""
import math
from contextlib import nullcontext
import os
import platform
import statistics
import sys
import time
import torch


def _cpu_model():
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _cpu_peak():
    # Process lifetime maximum. This includes Python, training and other live objects.
    if os.name == "nt":
        import ctypes as C
        from ctypes import wintypes as W

        class Counters(C.Structure):
            _fields_ = ([("cb", W.DWORD), ("PageFaultCount", W.DWORD)]
                        + [(field, C.c_size_t) for field in (
                            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")])

        process = C.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
        process.restype = W.HANDLE
        get_info = C.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_info.argtypes = [W.HANDLE, C.POINTER(Counters), W.DWORD]
        get_info.restype = W.BOOL
        counters = Counters()
        counters.cb = C.sizeof(counters)
        if not get_info(process(), C.byref(counters), counters.cb):
            raise C.WinError(C.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def benchmark(model, device):
    """Time a pre-loaded float32 digit classifier; inputs are already on device.

    Report median single-query wall latency and steady-state batched throughput.
    CPU peak_memory_bytes is deliberately null. cpu_process_peak_bytes is a
    diagnostic only. It requires one fresh process per model for comparisons. For CUDA, allocated bytes are
    measured after resetting allocator peaks; do not combine with a training run
    whose CUDA peak has not yet been recorded. No invocation loads actual data.
    """
    d = torch.device(device)
    if d.type not in ("cpu", "cuda"):
        raise ValueError("Expected a CPU or CUDA device")
    gpu = d.type == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if gpu:
        d = torch.device("cuda", d.index if d.index is not None else torch.cuda.current_device())
    else:
        d = torch.device("cpu")
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device != d or (tensor.is_floating_point() and tensor.dtype != torch.float32):
            raise ValueError("Move model and buffers to target device in float32 first")
    # Use only in a standalone, single-caller measurement process.
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    auto = torch.backends.cudnn.benchmark
    tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.cuda.device(d) if gpu else nullcontext():
            return _measure(model, d, gpu)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.benchmark = auto
        torch.set_float32_matmul_precision(precision)
        torch.set_num_threads(threads)


def _measure(model, d, gpu):
    flags = [(m, m.training) for m in model.modules()]
    warmup, repeats = 20, 100
    clock = time.perf_counter_ns
    def sync():
        if gpu:
            torch.cuda.synchronize(d)
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=d.type, enabled=False):
            sync()
            before = torch.cuda.memory_allocated(d) if gpu else None
            if gpu:
                torch.cuda.reset_peak_memory_stats(d)
            # One synthetic batch, reused at both batch sizes; no global RNG mutation.
            samples = torch.rand((128, 1, 8, 8), generator=torch.Generator(device="cpu").manual_seed(42),
                                 dtype=torch.float32, device="cpu").to(d)
            one = samples[:1]
            for x in (one, samples):
                logits = model(x)
                if not isinstance(logits, torch.Tensor) or logits.shape != (len(x), 10):
                    raise ValueError("Expected digit logits of shape (batch, 10)")
                if logits.dtype != torch.float32 or logits.device != d or not torch.isfinite(logits).all():
                    raise ValueError("Logits must be finite float32 values on the selected device")
                del logits
                for _ in range(warmup-1):
                    model(x)
            sync()
            elapsed = []
            for _ in range(repeats):
                t = clock()
                model(one)
                sync()
                elapsed.append((clock()-t)/1e6)
            sync()
            t = clock()
            for _ in range(repeats):
                model(samples)
            sync()
            batch_seconds = (clock()-t)*1e-9
            if batch_seconds <= 0 or min(elapsed) <= 0:
                raise RuntimeError('Timer resolution insufficient')
            peak = torch.cuda.max_memory_allocated(d) if gpu else _cpu_peak()
    finally:
        for m, flag in flags:
            m.training = flag
    return dict(
        hardware=torch.cuda.get_device_name(d) if gpu else _cpu_model(),
        device=str(d), torch_version=str(torch.__version__), platform=platform.platform(),
        cuda_version=torch.version.cuda if gpu else None, cpu_threads=torch.get_num_threads(),
        precision="float32, autocast off", matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark) if gpu else None,
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32) if gpu else None,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(d) if gpu else None,
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32) if gpu else None,
        warmup_per_batch_size=warmup, repetitions=repeats, latency_batch=1, throughput_batch=128,
        timing="perf_counter_ns wall clock; device-resident input; forward only; "
               + ("CUDA synchronized per latency sample and around throughput loop" if gpu else "CPU"),
        latency_ms=statistics.median(elapsed), latency_p95_ms=sorted(elapsed)[math.ceil(.95*repeats)-1],
        throughput_seconds=batch_seconds, throughput_ips=128*repeats/batch_seconds,
        params=sum(p.numel() for p in model.parameters()),
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        peak_memory_bytes=peak if gpu else None, cpu_process_peak_bytes=None if gpu else peak,
        cuda_peak_allocated_bytes=peak if gpu else None, cuda_baseline_bytes=before,
        cuda_delta_bytes=peak-before if gpu else None,
        memory_scope="CUDA process PyTorch allocator, including weights and inputs"
                     if gpu else "diagnostic only: process lifetime RSS, no model-specific measurement",
    )

