"""Utilities for Home augmentation preview rendering and OpenMix bank sampling."""

import gc
import re
from pathlib import Path

import numpy as np
import torch


VIZ_BANK_CACHE_KEYS = (
    "viz_openmix_bank_tensor",
    "viz_openmix_bank_tensor_path",
)


def clear_viz_bank_cache(st_session_state=None):
    """Release large OpenMix preview tensors held by the dashboard process."""
    if st_session_state is None:
        import streamlit as st

        ss = st.session_state
    else:
        ss = st_session_state
    cleared = False
    for key in VIZ_BANK_CACHE_KEYS:
        if key in ss:
            ss.pop(key, None)
            cleared = True
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return cleared


def aug_norm_info():
    return {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "cifar10-100": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
        "mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "mnist-emnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "emnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "fashion-mnist": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "svhn": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "tiny-imagenet": ((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
        "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    }


def aug_to_display(tensor_batch, dataset_key):
    mean, std = aug_norm_info().get(dataset_key, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    mean_t = torch.tensor(mean, dtype=tensor_batch.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor_batch.dtype).view(1, 3, 1, 1)
    x = tensor_batch.unsqueeze(0) if tensor_batch.dim() == 3 else tensor_batch
    x = x * std_t.to(x.device) + mean_t.to(x.device)
    x = torch.clamp(x, 0, 1)
    return x.squeeze(0).permute(1, 2, 0).numpy()


def white_panel_like_tensor(t_chw):
    """Match spatial size of normalized tensor [C,H,W]; white RGB for st.image."""
    _, h, w = t_chw.shape
    return np.ones((int(h), int(w), 3), dtype=np.float32)


def default_preview_known_classes(dataset: str) -> list[int]:
    """Use the canonical first-five known classes for method-only augmentation previews."""
    return [0, 1, 2, 3, 4]


def openmix_bank_dataset_stem(dataset: str) -> str:
    """Hybrid training uses the known-side full-train OpenMix bank."""
    d = str(dataset).lower()
    if d == "cifar10-100":
        return "cifar10"
    if d == "mnist-emnist":
        return "mnist"
    return str(dataset)


def _openmix_bank_root(dataset: str, datadir: Path) -> Path:
    return datadir / "openmix_neg_banks" / openmix_bank_dataset_stem(dataset)


def resolve_openmix_bank_path(dataset: str, gc: int, nv: int, datadir: Path, override: str) -> Path:
    """Default path: one full-train bank per dataset (global row index = full training index)."""
    if (override or "").strip():
        return Path(override.strip())
    root = _openmix_bank_root(dataset, datadir)
    stem = f"{openmix_bank_dataset_stem(dataset)}_fulltrain_gc{int(gc)}_nv{int(nv)}"
    legacy_root = datadir / "openmix_neg_banks"
    p6, p3 = root / f"{stem}_a6.pt", root / f"{stem}.pt"
    legacy_p6, legacy_p3 = legacy_root / f"{stem}_a6.pt", legacy_root / f"{stem}.pt"
    for candidate in (p6, p3, legacy_p6, legacy_p3):
        if candidate.is_file():
            return candidate
    return p6


def discover_openmix_bank_paths(dataset: str, datadir: Path) -> list[Path]:
    root = _openmix_bank_root(dataset, datadir)
    ds = openmix_bank_dataset_stem(dataset)
    legacy_root = datadir / "openmix_neg_banks"
    paths = []
    if root.is_dir():
        paths.extend(p for p in root.glob(f"{ds}_fulltrain_gc*_nv*.pt") if p.is_file())
    if legacy_root.is_dir():
        paths.extend(p for p in legacy_root.glob(f"{ds}_fulltrain_gc*_nv*.pt") if p.is_file())
    return sorted({p.resolve() for p in paths})


def parse_openmix_bank_filename(path: Path):
    """
    Parse `{dataset}_fulltrain_gc{gc}_nv{nv}[_a6].pt`.
    Returns (dataset, gc, nv) or None.
    """
    stem = path.stem
    if stem.endswith("_a6"):
        stem = stem[: -len("_a6")]
    m = re.match(r"^([a-zA-Z0-9-]+)_fulltrain_gc(\d+)_nv(\d+)$", stem)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def torch_load_bank(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_openmix_bank_tensor(st_session_state, bank_path: Path, force_reload: bool):
    """Cache full bank on CPU in session_state to avoid reloading large .pt every rerun."""
    key_t = "viz_openmix_bank_tensor"
    key_p = "viz_openmix_bank_tensor_path"
    path_s = str(bank_path.resolve())
    if force_reload:
        st_session_state.pop(key_t, None)
        st_session_state.pop(key_p, None)
    if st_session_state.get(key_p) != path_s or st_session_state.get(key_t) is None:
        if not bank_path.is_file():
            return None, f"Bank file not found: {bank_path}"
        payload = torch_load_bank(bank_path)
        b = payload.get("bank") if isinstance(payload, dict) else None
        if b is None or not torch.is_tensor(b):
            return None, "Invalid bank payload (missing tensor 'bank')."
        if b.dim() != 6:
            return None, f"Expected 6D bank [N,A,V,C,H,W], got dim {b.dim()} shape {tuple(b.shape)}."
        na = int(b.size(1))
        if na < 1:
            return None, f"Bank dim A must be at least 1; got A={na}."
        st_session_state[key_t] = b.cpu()
        st_session_state[key_p] = path_s
    return st_session_state[key_t], None


def negatives_from_openmix_bank_tensor(sample_idx: torch.Tensor, bank: torch.Tensor, mode: str, random_aug_indices=None):
    """
    Same indexing as training `build_custom_openmix_batch_from_bank`.
    random_aug_indices: subset of [0..A-1] used only for mode == bank_random.

    Expects ``bank`` on CPU; only ``B`` rows are gathered.
    """
    if bank.dim() != 6:
        return None, "Bank must be 6D [N,A,V,C,H,W]."
    if not bank.is_cpu:
        return (
            None,
            "Preview requires the OpenMix bank on CPU (reload the bank file). CUDA-resident full banks are not supported.",
        )
    B = int(sample_idx.numel())
    if B == 0:
        return bank.new_empty(0, *bank.shape[-3:]), None
    idx = sample_idx.detach().long().view(-1).cpu()
    N, n_aug, V = int(bank.size(0)), int(bank.size(1)), int(bank.size(2))
    if idx.min().item() < 0 or idx.max().item() >= N:
        return (
            None,
            f"Sample indices out of range for bank (N={N}): min={idx.min().item()} max={idx.max().item()}. "
            "Check known classes order matches the bank file.",
        )

    def _check_aug(a: int):
        if a >= n_aug:
            return f"This bank has A={n_aug} augmentation types; need slot {a} (full `_a6.pt`). Rebuild the bank."
        return None

    if str(mode).startswith("bank_slot:"):
        try:
            slot = int(str(mode).split(":", 1)[1])
        except ValueError:
            return None, f"Invalid bank slot mode: {mode}"
        err = _check_aug(slot)
        if err:
            return None, err
        aug_i = torch.full((B,), slot, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_random":
        pool = list(random_aug_indices) if random_aug_indices is not None else list(range(n_aug))
        pool = sorted({int(p) for p in pool if 0 <= int(p) < n_aug})
        if not pool:
            return None, "Random bank pool is empty (select pills in **Random bank mix** / match bank depth)."
        pool_t = torch.tensor(pool, dtype=torch.long)
        pos = torch.randint(0, pool_t.numel(), (B,))
        aug_i = pool_t[pos]
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_openmixup":
        err = _check_aug(0)
        if err:
            return None, err
        aug_i = torch.zeros(B, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_opencutout":
        err = _check_aug(1)
        if err:
            return None, err
        aug_i = torch.ones(B, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_opencutmix":
        err = _check_aug(2)
        if err:
            return None, err
        aug_i = torch.full((B,), 2, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_shuffle":
        err = _check_aug(3)
        if err:
            return None, err
        aug_i = torch.full((B,), 3, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_smoothshuffle":
        err = _check_aug(4)
        if err:
            return None, err
        aug_i = torch.full((B,), 4, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    elif mode == "bank_cutpaste":
        err = _check_aug(5)
        if err:
            return None, err
        aug_i = torch.full((B,), 5, dtype=torch.long)
        ver_i = torch.randint(0, V, (B,))
    else:
        return None, f"Unknown bank negative mode: {mode}"
    return bank[idx, aug_i, ver_i], None
