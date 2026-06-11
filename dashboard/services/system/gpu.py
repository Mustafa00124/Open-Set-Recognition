"""GPU memory and utilization collection via NVML.

This module is intentionally Streamlit-free. It talks to ``nvidia-ml-py``
(``pynvml`` import name), normalizes per-device memory/utilization data, and
returns plain dictionaries that dashboard panels, scripts, and agents can read
without importing UI code.
"""
from __future__ import annotations

try:
    import pynvml  # provided by nvidia-ml-py (pynvml package is deprecated)
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False

def _process_used_mb(p) -> int:
    """Get used GPU memory in MB from NVML process info. Handles attribute naming and sentinel values."""
    u = getattr(p, "usedGpuMemory", None) or getattr(p, "used_gpu_memory", None) or 0
    if u is None:
        return 0
    try:
        u = int(u)
    except (TypeError, ValueError):
        return 0
    # NVML returns bytes. On some drivers, sentinel values (no per-process accounting) are returned.
    if u <= 0:
        return 0
    if u in (2**32 - 1, 2**64 - 1):
        return 0
    if u > 1024**5:
        # Defensive guard for obviously invalid values.
        return 0
    return u // (1024 * 1024)
    
def _collect_processes_for_device(handle):
    """
    Return (procs, api_seen, api_success):
      - procs: list of NVML process structs
      - api_seen: at least one process-list API exists on this machine
      - api_success: at least one process-list API call succeeded
    """
    # Query several NVML APIs because process visibility differs by driver mode/OS.
    candidates = [
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetComputeRunningProcesses_v2",
        "nvmlDeviceGetComputeRunningProcesses",
        "nvmlDeviceGetGraphicsRunningProcesses_v3",
        "nvmlDeviceGetGraphicsRunningProcesses_v2",
        "nvmlDeviceGetGraphicsRunningProcesses",
    ]
    procs = []
    api_seen = False
    api_success = False
    for name in candidates:
        fn = getattr(pynvml, name, None)
        if not callable(fn):
            continue
        api_seen = True
        try:
            rows = fn(handle) or []
            api_success = True
            procs.extend(rows)
        except Exception:
            # Some APIs exist but are unsupported in current mode (expected on some setups).
            pass
    return procs, api_seen, api_success


def get_gpu_memory_by_process():
    """
    Return (total_mb, free_mb, pid_to_mb, devices_info, process_meta) or None if NVML unavailable.
    pid_to_mb: dict[pid, used_mb] for each process using GPU memory.
    devices_info: list of dicts with keys total_mb, free_mb, used_mb, gpu_util_pct, mem_util_pct (per device).
    process_meta: dict with process listing diagnostics.
    """
    if not _NVML_AVAILABLE:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        device_count = pynvml.nvmlDeviceGetCount()
        total_mb = 0
        free_mb = 0
        pid_to_mb = {}
        devices_info = []
        any_api_seen = False
        any_api_success = False
        for i in range(device_count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(h)
            dev_total = info.total // (1024 * 1024)
            dev_free = info.free // (1024 * 1024)
            dev_used = info.used // (1024 * 1024)
            total_mb += dev_total
            free_mb += dev_free
            gpu_util = None
            mem_util = None
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                gpu_util = getattr(util, "gpu", None) or getattr(util, "gpuUtil", None)
                mem_util = getattr(util, "memory", None) or getattr(util, "memoryUtil", None)
            except Exception:
                pass
            devices_info.append({
                "total_mb": dev_total,
                "free_mb": dev_free,
                "used_mb": dev_used,
                "gpu_util_pct": gpu_util,
                "mem_util_pct": mem_util,
            })
            procs, api_seen, api_success = _collect_processes_for_device(h)
            any_api_seen = any_api_seen or api_seen
            any_api_success = any_api_success or api_success
            for p in procs:
                pid = getattr(p, "pid", None)
                if pid is None:
                    continue
                used = _process_used_mb(p)
                pid_to_mb[pid] = pid_to_mb.get(pid, 0) + used
        process_meta = {
            "api_seen": any_api_seen,
            "api_success": any_api_success,
            "pid_count": len(pid_to_mb),
        }
        return total_mb, free_mb, pid_to_mb, devices_info, process_meta
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def get_gpu_usage() -> dict | None:
    """
    Returns None if NVML unavailable, else:
    {
        "available": True,
        "total_mb": int,
        "used_mb": int,
        "free_mb": int,
        "other_mb": int,
        "devices": [ {"total_mb", "free_mb", "used_mb", "gpu_util_pct", "mem_util_pct" }, ... ],
        "gpu_util_pct": int | None,   # max across devices (for display)
        "mem_util_pct": float | None  # overall used/total * 100
    }
    """
    result = get_gpu_memory_by_process()
    if result is None:
        return {"available": False}
    total_mb, free_mb, pid_to_mb, devices_info, process_meta = result
    used_mb = total_mb - free_mb
    # We intentionally do not split by queue/process; all used VRAM is one bucket.
    other_mb = 0
    attributed_pid_total_mb = sum(pid_to_mb.values())
    process_attribution_available = process_meta.get("api_seen", False) and process_meta.get("api_success", False)
    attribution_note = None
    if used_mb > 0 and (not process_attribution_available or attributed_pid_total_mb == 0):
        attribution_note = "Per-process GPU attribution is limited on this driver/mode."
    gpu_util_pct = None
    if devices_info:
        utils = [d.get("gpu_util_pct") for d in devices_info if d.get("gpu_util_pct") is not None]
        if utils:
            gpu_util_pct = max(utils)
    mem_util_pct = (100.0 * used_mb / total_mb) if total_mb > 0 else None
    return {
        "available": True,
        "total_mb": total_mb,
        "used_mb": used_mb,
        "free_mb": free_mb,
        "other_mb": other_mb,
        "devices": devices_info,
        "gpu_util_pct": gpu_util_pct,
        "mem_util_pct": mem_util_pct,
        "process_attribution_available": process_attribution_available,
        "attribution_note": attribution_note,
        "attributed_pid_total_mb": attributed_pid_total_mb,
    }
