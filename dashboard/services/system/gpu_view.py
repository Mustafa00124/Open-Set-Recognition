"""Presentation-ready GPU monitoring view models.

The raw GPU service returns dictionaries close to NVML. This module converts
those dictionaries into small dataclasses that are easier to render in
Streamlit, test in scripts, or inspect from an agent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GpuDeviceView:
    """One GPU device's normalized monitoring values."""

    label: str
    total_mb: int
    used_mb: int
    free_mb: int
    gpu_util_pct: float | None
    mem_util_pct: float | None


@dataclass(frozen=True)
class GpuUsageView:
    """Presentation model for a GPU monitor panel."""

    available: bool
    total_mb: int = 0
    used_mb: int = 0
    free_mb: int = 0
    gpu_util_pct: float | None = None
    mem_util_pct: float | None = None
    devices: tuple[GpuDeviceView, ...] = ()
    attribution_note: str | None = None
    process_attribution_available: bool = False

    @property
    def vram_pct(self) -> float | None:
        if self.total_mb <= 0:
            return None
        return 100.0 * float(self.used_mb) / float(self.total_mb)


def build_gpu_usage_view(raw_usage) -> GpuUsageView:
    """Convert raw ``get_gpu_usage`` output into a stable view model."""
    if not raw_usage or not raw_usage.get("available"):
        return GpuUsageView(available=False)

    devices = []
    for idx, device in enumerate(raw_usage.get("devices") or []):
        devices.append(
            GpuDeviceView(
                label=f"GPU {idx}",
                total_mb=int(device.get("total_mb") or 0),
                used_mb=int(device.get("used_mb") or 0),
                free_mb=int(device.get("free_mb") or 0),
                gpu_util_pct=device.get("gpu_util_pct"),
                mem_util_pct=device.get("mem_util_pct"),
            )
        )

    return GpuUsageView(
        available=True,
        total_mb=int(raw_usage.get("total_mb") or 0),
        used_mb=int(raw_usage.get("used_mb") or 0),
        free_mb=int(raw_usage.get("free_mb") or 0),
        gpu_util_pct=raw_usage.get("gpu_util_pct"),
        mem_util_pct=raw_usage.get("mem_util_pct"),
        devices=tuple(devices),
        attribution_note=raw_usage.get("attribution_note"),
        process_attribution_available=bool(raw_usage.get("process_attribution_available")),
    )
