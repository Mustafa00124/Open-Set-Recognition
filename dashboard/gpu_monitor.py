"""
GPU memory and utilization monitoring via nvidia-ml-py (NVML).
Maps running queues (runner_pid) to GPU memory using process tree.
"""
from __future__ import annotations

try:
    import pynvml  # provided by nvidia-ml-py (pynvml package is deprecated)
    _NVML_AVAILABLE = True
except Exception:
    _NVML_AVAILABLE = False

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except Exception:
    _PSUTIL_AVAILABLE = False


def _pid_tree_mb(pid_to_mb: dict[int, int], root_pid: int) -> int:
    """Sum GPU memory for root_pid and all its descendant PIDs."""
    if not _PSUTIL_AVAILABLE:
        return pid_to_mb.get(root_pid, 0)
    total = pid_to_mb.get(root_pid, 0)
    try:
        proc = psutil.Process(root_pid)
        for child in proc.children(recursive=True):
            total += pid_to_mb.get(child.pid, 0)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def _process_used_mb(p) -> int:
    """Get used GPU memory in MB from NVML process info. Handles attribute naming and Windows sentinel values."""
    u = getattr(p, "usedGpuMemory", None) or getattr(p, "used_gpu_memory", None) or 0
    if u is None:
        return 0
    try:
        u = int(u)
    except (TypeError, ValueError):
        return 0
    # NVML returns bytes; on Windows WDDM sometimes returns sentinel (e.g. 0xFFFFFFFF), cap at 24 GiB
    if 0 < u < 24 * 1024**3:
        return u // (1024 * 1024)
    return 0


def get_gpu_memory_by_process():
    """
    Return (total_mb, free_mb, pid_to_mb, devices_info) or None if NVML unavailable.
    pid_to_mb: dict[pid, used_mb] for each process using GPU memory.
    devices_info: list of dicts with keys total_mb, free_mb, used_mb, gpu_util_pct, mem_util_pct (per device).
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
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
                for p in procs:
                    pid = getattr(p, "pid", None)
                    if pid is None:
                        continue
                    used = _process_used_mb(p)
                    pid_to_mb[pid] = pid_to_mb.get(pid, 0) + used
            except Exception:
                pass
        return total_mb, free_mb, pid_to_mb, devices_info
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def get_queue_gpu_usage(running_queues: list[dict]) -> dict | None:
    """
    running_queues: list of queue dicts with 'id', 'name', 'runner_pid' (optional).
    Returns None if NVML unavailable, else:
    {
        "available": True,
        "total_mb": int,
        "used_mb": int,
        "free_mb": int,
        "by_queue": [ {"queue_id", "queue_name", "mb": int }, ... ],
        "other_mb": int,
        "devices": [ {"total_mb", "free_mb", "used_mb", "gpu_util_pct", "mem_util_pct" }, ... ],
        "gpu_util_pct": int | None,   # max across devices (for display)
        "mem_util_pct": float | None  # overall used/total * 100
    }
    """
    result = get_gpu_memory_by_process()
    if result is None:
        return {"available": False}
    total_mb, free_mb, pid_to_mb, devices_info = result
    used_mb = total_mb - free_mb
    by_queue = []
    for q in running_queues:
        runner_pid = q.get("runner_pid")
        name = q.get("name", q.get("id", "?"))
        qid = q.get("id", "")
        if runner_pid is None:
            by_queue.append({"queue_id": qid, "queue_name": name, "mb": 0})
            continue
        mb = _pid_tree_mb(pid_to_mb, runner_pid)
        by_queue.append({"queue_id": qid, "queue_name": name, "mb": mb})
    queue_total = sum(x["mb"] for x in by_queue)
    other_mb = max(0, used_mb - queue_total)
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
        "by_queue": by_queue,
        "other_mb": other_mb,
        "devices": devices_info,
        "gpu_util_pct": gpu_util_pct,
        "mem_util_pct": mem_util_pct,
    }
