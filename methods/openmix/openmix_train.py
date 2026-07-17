"""
OpenMix batch helpers for training: OpenMixup + OpenCutout + OpenCutmix (GrabCut),
concatenated with the mini-batch. Labels use k+1 convention: 0 = unknown, 1..k = known.
"""
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEG_BANK_ROOT = PROJECT_ROOT / "data" / "openmix_neg_banks"

# Negative bank: OpenMix (3) + MLS-style (3) × V stochastic draws per training sample.
OPENMIX_BANK_DEFAULT_STOCHASTIC_VERSIONS = 5
OPENMIX_BANK_LEGACY_NUM_AUG_TYPES = 3
OPENMIX_BANK_FULL_NUM_AUG_TYPES = 6
OPENMIX_BANK_AUG_NAMES = (
    "openmixup",
    "opencutout",
    "opencutmix",
    "shuffle",
    "smoothshuffle",
    "cutpaste",
)
MNIST_OPENMIX_BANK_AUG_NAMES = (
    "openmixup",
    "shuffle",
    "noise",
    "black",
    "white",
)

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.utils import make_grid, save_image

from methods.openmix.openmix import grabcut, flip_for_openset


def norm_params_for_dataset(dataset_name: str):
    """Return the normalization mean and standard deviation for a dataset."""
    d = (dataset_name or "cifar10").lower()
    if d == "cifar10-100":
        d = "cifar10"
    if d in ("cifar10", "svhn"):
        return (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    if d == "cifar100":
        return (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    if d in ("mnist", "mnist-emnist", "emnist", "fashion-mnist"):
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    if d == "tiny-imagenet":
        return (0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)
    if d == "imagenet":
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def _is_mnist_family_dataset(dataset_name: str) -> bool:
    """Return whether a dataset uses the MNIST-family negative-bank path."""
    return str(dataset_name or "").lower() in {"mnist", "mnist-emnist", "emnist", "fashion-mnist"}


def _norm_views(mean, std, device):
    """Create broadcastable normalization tensors on the requested device."""
    m = torch.tensor(mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    s = torch.tensor(std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    return m, s


def denormalize_batch(x, mean, std):
    """Convert a normalized image batch back to pixel space."""
    m, s = _norm_views(mean, std, x.device)
    return (x * s + m).clamp(0, 1)


def normalize_batch(x, mean, std):
    """Normalize a pixel-space image batch using dataset statistics."""
    m, s = _norm_views(mean, std, x.device)
    return (x - m) / s


def _fallback_negative_row(reference_row_cpu, mean, std):
    """
    Build one fallback negative in normalized training space.
    Randomly choose between:
      - uniform mid-gray image
      - clipped Gaussian noise image
    """
    c, h, w = reference_row_cpu.shape
    if torch.rand(1).item() < 0.5:
        img01 = torch.full((1, c, h, w), 0.5, dtype=reference_row_cpu.dtype)
    else:
        img01 = torch.randn((1, c, h, w), dtype=reference_row_cpu.dtype) * 0.25 + 0.5
        img01 = img01.clamp(0.0, 1.0)
    return normalize_batch(img01, mean, std)[0].cpu()


def openmixup_batch(X, mean, std):
    """OpenMixup: blend X with a randomly rotated copy (paper). X is normalized."""
    X01 = denormalize_batch(X, mean, std)
    mix_rate = 0.5
    out = []
    for i in range(X01.size(0)):
        d = X01[i : i + 1]
        d2 = d.clone()
        d2 = transforms.RandomRotation(360)(d2)
        mixed = mix_rate * d + (1 - mix_rate) * d2
        out.append(mixed)
    X_mix = torch.cat(out, 0)
    return normalize_batch(X_mix, mean, std)


def _trivial_masks_from_fg(selected_pic, selected_fg):
    """Build trivial masks (same layout as OpenCutout.grabcut)."""
    trivial_masks = []
    for j in range(selected_pic.size(0)):
        fg_mask = selected_fg[j : j + 1]
        h = max(1, int(selected_pic.shape[2] / 2))
        trivial_mask = F.interpolate(fg_mask, size=(h, h), mode="nearest")
        trivial_mask = (trivial_mask != 0).float()
        buff = torch.zeros_like(fg_mask)
        H, W = fg_mask.shape[2], fg_mask.shape[3]
        buff[:, :, H // 4 : H * 3 // 4, W // 4 : W * 3 // 4] = trivial_mask
        trivial_masks.append(buff)
    return torch.cat(trivial_masks, 0)


def _get_trivial_mask_crop(trivial_masks, batchsize):
    """Random crop of stacked trivial masks (OpenCutout.get_trivial_mask logic)."""
    if trivial_masks.numel() == 0 or batchsize <= 0:
        return None
    n = trivial_masks.size(0)
    shuffle_index = torch.randperm(n, device=trivial_masks.device)
    random_x = random.randint(0, max(0, trivial_masks.shape[2] - 1))
    random_y = random.randint(0, max(0, trivial_masks.shape[3] - 1))
    take = min(batchsize, n)
    selected_index = [shuffle_index[k].item() for k in range(take)]
    tensor = trivial_masks[selected_index]
    buff = torch.zeros(
        tensor.shape[0],
        tensor.shape[1],
        tensor.shape[2] * 2,
        tensor.shape[3] * 2,
        device=tensor.device,
        dtype=tensor.dtype,
    )
    buff[:, :, int(buff.shape[2] / 4) : int(buff.shape[2] / 4 * 3), int(buff.shape[3] / 4) : int(buff.shape[3] / 4 * 3)] = tensor
    h2 = int(buff.shape[2] / 2)
    return_mask = buff[
        :, :, random_x : random_x + h2, random_y : random_y + h2
    ]
    return return_mask[:batchsize]


def opencutout_tensors(selected_pic, selected_fg, selected_labels, device):
    """OpenCutout.generate logic on stacked tensors. [0,1] RGB. Targets: 0=unknown, 1..k=known."""
    if selected_pic is None or selected_pic.size(0) == 0:
        return None, None
    selected_labels = selected_labels.to(device)
    trivial_masks = _trivial_masks_from_fg(selected_pic, selected_fg)
    trivial_batch = _get_trivial_mask_crop(trivial_masks, selected_pic.shape[0])
    if trivial_batch is None:
        return None, None
    trivial_masks = trivial_batch[: selected_pic.shape[0]]

    negative_samples = selected_pic * ((selected_fg == 0).float())
    auxiliary_positive_samples = selected_pic * ((trivial_masks == 0).float())
    selected_index = torch.sum((selected_fg * ((auxiliary_positive_samples == 0).float())), dim=[1, 2, 3]) == 0
    auxiliary_positive_samples = auxiliary_positive_samples[selected_index]

    neg_targets = torch.zeros(negative_samples.size(0), dtype=torch.long, device=device)
    if auxiliary_positive_samples.numel() == 0:
        return negative_samples, neg_targets

    aux_targets = selected_labels[selected_index] + 1
    data = torch.cat([negative_samples, auxiliary_positive_samples], dim=0)
    targets = torch.cat([neg_targets, aux_targets], dim=0)
    return data, targets


def opencutmix_tensors(selected_pic, selected_fg, selected_labels, device):
    """OpenCutmix.generate logic on stacked tensors. Targets: 0=unknown, 1..k=known."""
    if selected_pic is None or selected_pic.size(0) == 0:
        return None, None
    selected_labels = selected_labels.to(device)
    trivial_masks = _trivial_masks_from_fg(selected_pic, selected_fg)
    masks = _get_trivial_mask_crop(trivial_masks, selected_pic.shape[0])
    if masks is None:
        return None, None
    masks = masks[: selected_pic.shape[0]]
    filler = flip_for_openset(selected_pic)

    negative_samples = selected_pic * ((selected_fg == 0).float()) * 0.5 + filler * ((selected_fg == 1).float()) * 0.5
    masks_judge = selected_pic * ((masks == 0).float())
    auxiliary_positive_samples = selected_pic * ((masks == 0).float()) * 0.5 + filler * ((masks == 1).float()) * 0.5
    selected_index = torch.sum((selected_fg * ((masks_judge == 0).float())), dim=[1, 2, 3]) == 0
    auxiliary_positive_samples = auxiliary_positive_samples[selected_index]

    neg_targets = torch.zeros(negative_samples.size(0), dtype=torch.long, device=device)
    if auxiliary_positive_samples.numel() == 0:
        return negative_samples, neg_targets

    aux_targets = selected_labels[selected_index] + 1
    data = torch.cat([negative_samples, auxiliary_positive_samples], dim=0)
    targets = torch.cat([neg_targets, aux_targets], dim=0)
    return data, targets


def compute_openmix_components(X, y, dataset_name, device, max_grabcut=32):
    """
    Same pipeline as build_openmix_batch but returns tensors for visualization/saving (not concatenated).
    Keys (all image tensors are in normalized training space unless noted):
      - original, openmixup: [B,3,H,W]
      - grabcut_ok: bool
      - opencutout / opencutout_t, opencutmix / opencutmix_t: normalized like training, or None
      - opencutout_unknown / opencutmix_unknown: [0,1] pixel slices (from GrabCut path; same as sp, not z-scored)
      - opencutout_aux / opencutmix_aux: known-auxiliary rows in [0,1], or None if empty
    Returns None if X is not 3-channel.
    """
    if X.size(1) != 3:
        return None
    mean, std = norm_params_for_dataset(dataset_name)
    X_mix = openmixup_batch(X, mean, std)
    out = {
        "original": X.detach(),
        "openmixup": X_mix.detach(),
        "mean": mean,
        "std": std,
        "grabcut_ok": False,
        "opencutout": None,
        "opencutout_t": None,
        "opencutmix": None,
        "opencutmix_t": None,
        "opencutout_unknown": None,
        "opencutout_aux": None,
        "opencutmix_unknown": None,
        "opencutmix_aux": None,
    }

    X01 = denormalize_batch(X, mean, std)
    n = min(X.size(0), max_grabcut)
    X01 = X01[:n].detach().cpu()
    y_cpu = y[:n].detach().cpu()
    sp, sf, sl = _run_grabcut_batch(X01, y_cpu, n)
    if sp is None:
        return out

    out["grabcut_ok"] = True
    sp = sp.to(device)
    sf = sf.to(device)
    d2, t2 = opencutout_tensors(sp, sf, sl, device)
    d3, t3 = opencutmix_tensors(sp, sf, sl, device)
    if d2 is not None and t2 is not None:
        n_unk = int((t2 == 0).sum().item())
        d2n = normalize_batch(d2, mean, std)
        out["opencutout"] = d2n.detach()
        out["opencutout_t"] = t2.detach()
        # d2 is already [0,1] RGB from GrabCut (same space as sp); do not denormalize again — zeros would
        # become mean (e.g. 0.5 grey for MNIST-style norms) and hide the actual background/digit structure.
        unk, aux = d2[:n_unk], d2[n_unk:]
        out["opencutout_unknown"] = unk.detach().cpu().clamp(0, 1)
        if aux.numel() > 0:
            out["opencutout_aux"] = aux.detach().cpu().clamp(0, 1)
    if d3 is not None and t3 is not None:
        n_unk = int((t3 == 0).sum().item())
        d3n = normalize_batch(d3, mean, std)
        out["opencutmix"] = d3n.detach()
        out["opencutmix_t"] = t3.detach()
        unk, aux = d3[:n_unk], d3[n_unk:]
        out["opencutmix_unknown"] = unk.detach().cpu().clamp(0, 1)
        if aux.numel() > 0:
            out["opencutmix_aux"] = aux.detach().cpu().clamp(0, 1)
    return out


def save_openmix_sample_images(
    X,
    y,
    dataset_name,
    device,
    max_grabcut,
    method_name,
    save_dir_base="methods/sample_images",
    dataset_name_str=None,
    max_save=8,
):
    """
    Save OpenMix components under sample_images/<method>/<dataset>/openmix/{...}/.
    Convenience wrapper: runs compute_openmix_components then save_openmix_sample_images_from_comp.
    """
    comp = compute_openmix_components(X, y, dataset_name, device, max_grabcut=max_grabcut)
    if comp is None:
        return None
    return save_openmix_sample_images_from_comp(
        comp, method_name, save_dir_base=save_dir_base, dataset_name_str=dataset_name_str, max_save=max_save
    )


def save_openmix_sample_images_from_comp(
    comp,
    method_name,
    save_dir_base="methods/sample_images",
    dataset_name_str=None,
    max_save=8,
):
    """Save from a dict returned by compute_openmix_components (no extra GrabCut)."""
    if comp is None:
        return None
    root = Path(save_dir_base) / "sample_images" / str(method_name)
    if dataset_name_str:
        root = root / str(dataset_name_str)
    root = root / "openmix"
    root.mkdir(parents=True, exist_ok=True)

    def _save_tensor_folder(name, t, limit, normalize=True):
        """Write a bounded set of tensors into one named sample-image folder."""
        if t is None or t.numel() == 0:
            return
        sub = root / name
        sub.mkdir(parents=True, exist_ok=True)
        m = min(int(t.size(0)), limit)
        for i in range(m):
            save_image(t[i : i + 1], sub / f"sample_{i}.png", normalize=normalize, padding=2)

    n = max_save
    _save_tensor_folder("original", comp["original"][:n].detach().cpu(), n, normalize=True)
    _save_tensor_folder("openmixup", comp["openmixup"][:n].detach().cpu(), n, normalize=True)
    if comp["opencutout_unknown"] is not None:
        _save_tensor_folder("opencutout_unknown", comp["opencutout_unknown"][:n], n, normalize=False)
    if comp.get("opencutout_aux") is not None:
        _save_tensor_folder("opencutout_aux", comp["opencutout_aux"][:n], n, normalize=False)
    if comp["opencutmix_unknown"] is not None:
        _save_tensor_folder("opencutmix_unknown", comp["opencutmix_unknown"][:n], n, normalize=False)
    if comp.get("opencutmix_aux") is not None:
        _save_tensor_folder("opencutmix_aux", comp["opencutmix_aux"][:n], n, normalize=False)

    for label, key in (("original", "original"), ("openmixup", "openmixup")):
        t = comp[key][: min(n, comp[key].size(0))].detach().cpu()
        if t.numel():
            save_image(make_grid(t, nrow=min(4, t.size(0)), padding=2), root / f"grid_{label}.png", normalize=True)

    return root


def build_openmix_batch_from_comp(X, y, comp):
    """Build training batch from compute_openmix_components output."""
    if comp is None:
        return None, None
    X_mix = comp["openmixup"]
    if not comp["grabcut_ok"]:
        X_cat = torch.cat([X, X_mix], dim=0)
        y_cat = torch.cat([y + 1, y + 1], dim=0)
        return X_cat, y_cat
    parts_x = [X, X_mix]
    parts_y = [y + 1, y + 1]
    for d, t in ((comp["opencutout"], comp["opencutout_t"]), (comp["opencutmix"], comp["opencutmix_t"])):
        if d is None or t is None:
            continue
        parts_x.append(d)
        parts_y.append(t)
    X_cat = torch.cat(parts_x, dim=0)
    y_cat = torch.cat(parts_y, dim=0)
    return X_cat, y_cat


def _run_grabcut_batch(X01_cpu, y_cpu, max_samples):
    """X01: [B,3,H,W] in [0,1] on CPU. y: [B] long."""
    pics, fgs, labs = [], [], []
    B = min(X01_cpu.size(0), max_samples)
    for i in range(B):
        pic, fg, lab = grabcut(X01_cpu[i : i + 1], y_cpu[i : i + 1], 0.1, 0.8, iterations=5)
        if pic is None:
            continue
        pics.append(pic)
        fgs.append(fg)
        labs.append(lab)
    if not pics:
        return None, None, None
    return torch.cat(pics, 0), torch.cat(fgs, 0), torch.cat(labs, 0).view(-1).long()


def build_openmix_batch(X, y, dataset_name, device, max_grabcut=32):
    """
    Build concatenated batch: X, OpenMixup(X), OpenCutout(X), OpenCutmix(X).
    Returns normalized tensors and targets for k+1 CE: 0 = unknown, 1..k = known (y is 0..k-1).
    Returns (None, None) only if inputs are not 3-channel RGB. If GrabCut fails for every image in
    the GrabCut slice, falls back to concatenating X with OpenMixup(X) only (no OpenCutout/OpenCutmix).
    """
    comp = compute_openmix_components(X, y, dataset_name, device, max_grabcut=max_grabcut)
    return build_openmix_batch_from_comp(X, y, comp)


def _first_unknown_row(normalized_batch, targets):
    """Pick first row whose target is 0 (unknown) in OpenCutout/OpenCutmix tensors; else row 0."""
    if normalized_batch is None or targets is None or normalized_batch.numel() == 0:
        return None
    unk = (targets == 0).nonzero(as_tuple=False)
    if unk.numel() == 0:
        return normalized_batch[0].clone()
    return normalized_batch[unk[0, 0]].clone()


def _normalized_unknown_opencutout_once(sp, sf, sl, mean, std, device):
    """One stochastic OpenCutout draw: random trivial mask/crop inside opencutout_tensors."""
    d2, t2 = opencutout_tensors(sp, sf, sl, device)
    if d2 is None or t2 is None:
        return None
    d2n = normalize_batch(d2, mean, std)
    return _first_unknown_row(d2n, t2)


def _normalized_unknown_opencutmix_once(sp, sf, sl, mean, std, device):
    """One stochastic OpenCutmix draw (includes random flip_for_openset and mask/crop)."""
    d3, t3 = opencutmix_tensors(sp, sf, sl, device)
    if d3 is None or t3 is None:
        return None
    d3n = normalize_batch(d3, mean, std)
    return _first_unknown_row(d3n, t3)


def build_per_sample_openmix_negative_bank_cube(
    Xb,
    yb,
    dataset_name,
    device,
    max_grabcut=32,
    num_stochastic_versions=None,
):
    """
    One training image batch [1,3,H,W]: build [3, V, C, H, W] on CPU.
    Axis 0: OpenMixup, OpenCutout (unknown), OpenCutmix (unknown).
    Axis 1: V independent stochastic instantiations per type (rotation / mask / filler randomness).
    GrabCut runs once per image; cutout/cutmix reuse sp,sf,sl with fresh stochastic ops each version.
    Returns (cube, valid_mask) where valid_mask is [3, V] and marks which stored slots are native
    OpenMix-family outputs (False means a fallback gray/noise image was stored instead).
    """
    if num_stochastic_versions is None:
        num_stochastic_versions = OPENMIX_BANK_DEFAULT_STOCHASTIC_VERSIONS
    V = int(num_stochastic_versions)
    if V < 1:
        raise ValueError("num_stochastic_versions must be >= 1")

    mean, std = norm_params_for_dataset(dataset_name)

    mixup_rows = []
    for _ in range(V):
        xm = openmixup_batch(Xb, mean, std)
        mixup_rows.append(xm[0].detach().cpu())
    mixup_stack = torch.stack(mixup_rows, dim=0)
    mixup_valid = torch.ones(V, dtype=torch.bool)

    X01 = denormalize_batch(Xb, mean, std)[:1].detach().cpu()
    y_cpu = yb[:1].detach().cpu()
    gc_n = max(1, min(int(max_grabcut), int(Xb.size(0))))
    sp, sf, sl = _run_grabcut_batch(X01, y_cpu, gc_n)

    if sp is None:
        cutout_stack = torch.stack(
            [_fallback_negative_row(mixup_stack[0], mean, std) for _ in range(V)], dim=0
        )
        cutmix_stack = torch.stack(
            [_fallback_negative_row(mixup_stack[0], mean, std) for _ in range(V)], dim=0
        )
        cutout_valid = torch.zeros(V, dtype=torch.bool)
        cutmix_valid = torch.zeros(V, dtype=torch.bool)
    else:
        sp_d = sp.to(device)
        sf_d = sf.to(device)
        sl_d = sl.to(device)
        cutout_rows = []
        cutmix_rows = []
        cutout_valid = []
        cutmix_valid = []
        for _ in range(V):
            u = _normalized_unknown_opencutout_once(sp_d, sf_d, sl_d, mean, std, device)
            if u is None:
                u = _fallback_negative_row(mixup_stack[0], mean, std)
                cutout_valid.append(False)
            else:
                u = u.detach().cpu()
                cutout_valid.append(True)
            cutout_rows.append(u)
            v = _normalized_unknown_opencutmix_once(sp_d, sf_d, sl_d, mean, std, device)
            if v is None:
                v = _fallback_negative_row(mixup_stack[0], mean, std)
                cutmix_valid.append(False)
            else:
                v = v.detach().cpu()
                cutmix_valid.append(True)
            cutmix_rows.append(v)
        cutout_stack = torch.stack(cutout_rows, dim=0)
        cutmix_stack = torch.stack(cutmix_rows, dim=0)
        cutout_valid = torch.tensor(cutout_valid, dtype=torch.bool)
        cutmix_valid = torch.tensor(cutmix_valid, dtype=torch.bool)

    cube = torch.stack([mixup_stack, cutout_stack, cutmix_stack], dim=0)
    valid_mask = torch.stack([mixup_valid, cutout_valid, cutmix_valid], dim=0)
    return cube, valid_mask


def parse_openmix_bank_active_augs(spec, n_aug_types: int):
    """
    Which bank augmentation indices (0..n_aug_types-1) participate in random sampling during training.
    spec: 'all' / '' or comma-separated ints, e.g. '0,1,2,5'.
    """
    s = (spec or "all").strip().lower()
    if s in ("", "all", "*"):
        return list(range(int(n_aug_types)))
    out = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        i = int(p)
        if i < 0 or i >= int(n_aug_types):
            raise ValueError(
                f"openmix_bank_active_augs: index {i} invalid for bank with num_aug_types={n_aug_types}"
            )
        out.append(i)
    out = sorted(set(out))
    if not out:
        raise ValueError("openmix_bank_active_augs: empty after parsing")
    return out


def build_per_sample_mls_negative_bank_cube(x_norm_cpu, grid_size, perm_path, num_stochastic_versions):
    """
    x_norm_cpu: [1, 3, H, W] float CPU (same normalized space as training).
    Returns [3, V, C, H, W]: shuffle, smoothshuffle (shuffle+edge blur), cutpaste.
    """
    V = int(num_stochastic_versions)
    if V < 1:
        raise ValueError("num_stochastic_versions must be >= 1")
    base = Path(perm_path)
    # Separate file per grid size so we never load a legacy `permutations.pt` built for the wrong patch count.
    pp = base.parent / f"{base.stem}_openmix_g{int(grid_size)}{base.suffix}"
    pp.parent.mkdir(parents=True, exist_ok=True)
    num_patches = int(grid_size) ** 2
    need_gen = True
    if pp.is_file():
        try:
            t = torch.load(str(pp), map_location="cpu", weights_only=True)
        except TypeError:
            t = torch.load(str(pp), map_location="cpu")
        if t.dim() == 2 and int(t.size(1)) == num_patches:
            need_gen = False
    if need_gen:
        from methods.augmentations.custom_negatives import generate_permutations
        generate_permutations(grid_size=int(grid_size), save_path=str(pp.resolve()))
    from methods.augmentations.custom_negatives import cut, generate_shuffled_tensors, smooth_patch_edges
    path_s = str(pp.resolve())
    sh_rows, sm_rows, cp_rows = [], [], []
    for _ in range(V):
        sh, _ = generate_shuffled_tensors(x_norm_cpu.clone(), grid_size=int(grid_size), path=path_s)
        sh_rows.append(sh[0].clone())
        sm = smooth_patch_edges(sh.clone(), grid_size=int(grid_size), blur_kernel_size=5)
        sm_rows.append(sm[0].clone())
        cp_rows.append(cut(x_norm_cpu.clone())[0].clone())
    return torch.stack(sh_rows, dim=0), torch.stack(sm_rows, dim=0), torch.stack(cp_rows, dim=0)


def build_per_sample_mnist_negative_bank_cube(Xb, dataset_name, num_stochastic_versions, perm_path):
    """
    MNIST-family bank layout: OpenMixup, Shuffle, Noise, Black, White.
    These replace OpenCutout/OpenCutmix and omit smoothshuffle/cutpaste.
    """
    V = int(num_stochastic_versions)
    if V < 1:
        raise ValueError("num_stochastic_versions must be >= 1")
    mean, std = norm_params_for_dataset(dataset_name)
    x_cpu = Xb.detach().cpu()

    mixup_rows = []
    for _ in range(V):
        mixup_rows.append(openmixup_batch(Xb, mean, std)[0].detach().cpu())
    mixup_stack = torch.stack(mixup_rows, dim=0)

    from methods.augmentations.custom_negatives import generate_shuffled_tensors

    sh_rows = []
    # MNIST images are small; 2x2 shuffling gives visible structure without producing near-empty tiles.
    base = Path(perm_path)
    pp = base.parent / "permutations_openmix_mnist_g2.pt"
    if not pp.is_file():
        from methods.augmentations.custom_negatives import generate_permutations

        generate_permutations(grid_size=2, save_path=str(pp.resolve()))
    for _ in range(V):
        sh, _ = generate_shuffled_tensors(x_cpu.clone(), grid_size=2, path=str(pp.resolve()))
        sh_rows.append(sh[0].clone())
    shuffle_stack = torch.stack(sh_rows, dim=0)

    c, h, w = x_cpu.shape[-3:]
    noise01 = torch.rand((V, c, h, w), dtype=x_cpu.dtype)
    black01 = torch.zeros((V, c, h, w), dtype=x_cpu.dtype)
    white01 = torch.ones((V, c, h, w), dtype=x_cpu.dtype)
    noise_stack = normalize_batch(noise01, mean, std).cpu()
    black_stack = normalize_batch(black01, mean, std).cpu()
    white_stack = normalize_batch(white01, mean, std).cpu()

    cube = torch.stack([mixup_stack, shuffle_stack, noise_stack, black_stack, white_stack], dim=0)
    valid = torch.ones((len(MNIST_OPENMIX_BANK_AUG_NAMES), V), dtype=torch.bool)
    return cube, valid


def build_per_sample_full_negative_bank_cube(
    Xb,
    yb,
    dataset_name,
    device,
    max_grabcut=32,
    num_stochastic_versions=None,
    grid_size=2,
    perm_path=str(NEG_BANK_ROOT / "permutations.pt"),
):
    """
    [6, V, C, H, W] on CPU plus [6, V] validity mask:
    OpenMixup, OpenCutout, OpenCutmix, shuffle, smoothshuffle, cutpaste.
    """
    if num_stochastic_versions is None:
        num_stochastic_versions = OPENMIX_BANK_DEFAULT_STOCHASTIC_VERSIONS
    if _is_mnist_family_dataset(dataset_name):
        return build_per_sample_mnist_negative_bank_cube(
            Xb, dataset_name, num_stochastic_versions=num_stochastic_versions, perm_path=perm_path
        )
    om, om_valid = build_per_sample_openmix_negative_bank_cube(
        Xb, yb, dataset_name, device, max_grabcut=max_grabcut, num_stochastic_versions=num_stochastic_versions
    )
    x_cpu = Xb.detach().cpu()
    sh, sm, cp = build_per_sample_mls_negative_bank_cube(
        x_cpu, grid_size=grid_size, perm_path=perm_path, num_stochastic_versions=num_stochastic_versions
    )
    mls = torch.stack([sh, sm, cp], dim=0)
    mls_valid = torch.ones((3, int(num_stochastic_versions)), dtype=torch.bool)
    return torch.cat([om, mls], dim=0), torch.cat([om_valid, mls_valid], dim=0)


def build_custom_openmix_batch_from_bank(
    X,
    y,
    sample_indices,
    bank,
    device=None,
    active_aug_indices=None,
    valid_mask=None,
    active_aug_groups=None,
):
    """
    Training-time batch builder for method openmix_bank.

    Concatenate originals with one negative per sample: uniform over selected aug groups, uniform within the
    selected group, then uniform over V stored stochastic versions. If active_aug_groups is not provided, each
    active_aug_indices entry is treated as its own group. A provided valid_mask is metadata only: False entries
    mean fallback gray/noise content was stored for that aug/version slot, but the slot remains trainable/selectable.

    Label layout (CrossEntropyLoss, out_dim = k+1):
      - Rows 0..B-1: known class targets y+1  (logit indices 1..k; 0 reserved for unknown).
      - Rows B..2B-1: all 0  (train model to assign OpenMix-style negatives to the unknown head).

    sample_indices: **global** training indices (rows into the full-train bank ``[N_full, A, V, C, H, W]``).
    Bank shape [N, A, V, C, H, W] with A determined by the bank family.

    **Memory:** If ``bank`` is on CPU and ``X`` is on CUDA, only this batch's negatives are copied to GPU
    (full bank stays on CPU). If ``bank`` already lives on the same device as ``X``, all indexing runs there
    (optional for small banks that fit in VRAM).
    """
    if device is None:
        device = X.device
    B = X.size(0)
    if B == 0:
        return X, y
    if bank.dim() != 6:
        raise ValueError(
            f"openmix bank must have shape [N, A, V, C, H, W]; got dim {bank.dim()} "
            f"(rebuild with precompute_openmix_negative_bank)"
        )
    n_aug, V = int(bank.size(1)), int(bank.size(2))
    if n_aug < 1:
        raise ValueError(f"bank expected at least one augmentation type on dim 1, got {n_aug}")
    use_gpu_bank = bank.device.type == device.type and bank.device == device
    if active_aug_groups is not None:
        groups_cpu = []
        for group in active_aug_groups:
            g = torch.as_tensor(group, dtype=torch.long).flatten()
            if g.numel() < 1:
                raise ValueError("active_aug_groups must not contain empty groups")
            if (g < 0).any() or (g >= n_aug).any():
                raise ValueError(f"active_aug_groups entries must be within [0, {n_aug})")
            groups_cpu.append(g)
        if not groups_cpu:
            raise ValueError("active_aug_groups must be non-empty")
    else:
        if active_aug_indices is None:
            pool_cpu = torch.arange(n_aug, dtype=torch.long)
        else:
            pool_cpu = torch.as_tensor(active_aug_indices, dtype=torch.long)
        if pool_cpu.numel() < 1:
            raise ValueError("active_aug_indices must be non-empty")
        if (pool_cpu < 0).any() or (pool_cpu >= n_aug).any():
            raise ValueError(f"active_aug_indices must be within [0, {n_aug})")
        groups_cpu = [pool_cpu[i : i + 1] for i in range(pool_cpu.numel())]
    if valid_mask is not None:
        valid_cpu = valid_mask if valid_mask.device.type == "cpu" else valid_mask.detach().cpu()
        if valid_cpu.shape != bank.shape[:3]:
            raise ValueError(
                f"valid_mask must have shape [N, A, V] matching bank[:3]; got {tuple(valid_cpu.shape)} "
                f"vs {tuple(bank.shape[:3])}"
            )

    idx_cpu = sample_indices.detach().cpu().to(dtype=torch.long).view(B)
    if idx_cpu.max() >= bank.size(0) or idx_cpu.min() < 0:
        raise IndexError("sample_indices out of range for openmix negative bank")
    group_pos = torch.randint(0, len(groups_cpu), (B,), dtype=torch.long)
    aug_cpu = torch.empty(B, dtype=torch.long)
    for group_idx, group in enumerate(groups_cpu):
        mask = group_pos == group_idx
        count = int(mask.sum().item())
        if count:
            aug_cpu[mask] = group[torch.randint(0, group.numel(), (count,), dtype=torch.long)]
    ver_cpu = torch.randint(0, V, (B,), dtype=torch.long)

    if use_gpu_bank:
        bank_t = bank.to(device=device, dtype=X.dtype)
        idx = idx_cpu.to(device=device)
        aug_i = aug_cpu.to(device=device)
        ver_i = ver_cpu.to(device=device)
        neg = bank_t[idx, aug_i, ver_i]
    else:
        if device.type == "cuda" and bank.device.type != "cpu":
            raise TypeError(
                "openmix_bank: when training on CUDA, keep the precomputed bank on CPU, or place the "
                "entire bank on the same CUDA device as the batch. Mixed/off-device CUDA banks are not supported."
            )
        bank_cpu = bank if bank.device.type == "cpu" else bank.detach().cpu()
        neg_cpu = bank_cpu[idx_cpu, aug_cpu, ver_cpu].to(dtype=X.dtype)
        non_blocking = device.type == "cuda" and neg_cpu.is_pinned()
        neg = neg_cpu.to(device=device, non_blocking=non_blocking)
    # Single forward: [ originals | negatives ] — negatives are not mixed into the same tensor row as openmix() does.
    X_cat = torch.cat([X, neg], dim=0)
    y_known = y + 1
    y_neg = torch.zeros(X.size(0), dtype=torch.long, device=device)
    y_cat = torch.cat([y_known, y_neg], dim=0)
    return X_cat, y_cat


def precompute_openmix_negative_bank(
    train_dataset,
    dataset_name,
    device,
    max_grabcut=32,
    out_path=None,
    show_progress=True,
    num_stochastic_versions=None,
    grid_size=2,
    perm_path=str(NEG_BANK_ROOT / "permutations.pt"),
    bank_dtype="float32",
    dense_bank_row_indices=False,
):
    """
    Build [N, 6, V, C, H, W] plus [N, 6, V] validity mask: per training index — OpenMixup, OpenCutout,
    OpenCutmix (GrabCut once per image), plus shuffle, smoothshuffle, cutpaste. Legacy on-disk banks may still be
    [N,3,V,...] with no validity mask.
    """
    from tqdm import tqdm

    if num_stochastic_versions is None:
        num_stochastic_versions = OPENMIX_BANK_DEFAULT_STOCHASTIC_VERSIONS
    V = int(num_stochastic_versions)
    dtype_key = str(bank_dtype or "float32").strip().lower()
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
    }
    if dtype_key not in dtype_map:
        raise ValueError(f"Unsupported bank_dtype {bank_dtype!r}; expected float32 or float16")
    storage_dtype = dtype_map[dtype_key]

    n = len(train_dataset)
    if n == 0:
        raise ValueError("empty train dataset for openmix negative bank")
    dense_bank = None
    dense_valid_mask = None
    dense_sample_ids = None
    source_row_indices = None
    source_sample_ids = list(getattr(train_dataset, "sample_ids", []) or [])
    if dense_bank_row_indices:
        raw_indices = getattr(train_dataset, "dataidxs", None)
        if raw_indices is None:
            raise ValueError("dense_bank_row_indices=True requires train_dataset.dataidxs")
        source_row_indices = torch.as_tensor(raw_indices, dtype=torch.long)
        if source_row_indices.numel() != n:
            raise ValueError(
                f"dense_bank_row_indices=True requires one row index per sample; got "
                f"{source_row_indices.numel()} indices for {n} samples"
            )
        if int(source_row_indices.min().item()) < 0:
            raise ValueError("dense_bank_row_indices=True requires non-negative row indices")
        dense_n = int(source_row_indices.max().item()) + 1
        if len(source_sample_ids) == n:
            dense_sample_ids = [None] * dense_n
    else:
        rows = []
        valid_rows = []
    iterator = range(n)
    if show_progress:
        iterator = tqdm(iterator, desc="OpenMix negative bank")
    for i in iterator:
        x, y = train_dataset[i]
        if not torch.is_tensor(x):
            raise TypeError("openmix bank precompute expects tensor images from dataset")
        if x.dim() != 3 or x.size(0) != 3:
            raise ValueError(
                f"openmix bank requires 3-channel images; got shape {tuple(x.shape)} at index {i}"
            )
        yi = y.item() if torch.is_tensor(y) else int(y)
        Xb = x.unsqueeze(0).to(device)
        yb = torch.tensor([yi], dtype=torch.long, device=device)
        cube, valid = build_per_sample_full_negative_bank_cube(
            Xb,
            yb,
            dataset_name,
            device,
            max_grabcut=max_grabcut,
            num_stochastic_versions=V,
            grid_size=int(grid_size),
            perm_path=str(perm_path),
        )
        cube_cpu = cube.to(dtype=storage_dtype, device="cpu")
        valid_cpu = valid.to(device="cpu")
        if dense_bank_row_indices:
            row_idx = int(source_row_indices[i].item())
            if dense_bank is None:
                dense_bank = torch.zeros(
                    (dense_n, *cube_cpu.shape),
                    dtype=storage_dtype,
                    device="cpu",
                )
                dense_valid_mask = torch.zeros(
                    (dense_n, *valid_cpu.shape),
                    dtype=torch.bool,
                    device="cpu",
                )
            dense_bank[row_idx] = cube_cpu
            dense_valid_mask[row_idx] = valid_cpu
            if dense_sample_ids is not None:
                dense_sample_ids[row_idx] = source_sample_ids[i]
        else:
            rows.append(cube_cpu)
            valid_rows.append(valid_cpu)
    if dense_bank_row_indices:
        bank = dense_bank
        valid_mask = dense_valid_mask
        sample_ids = dense_sample_ids
        bank_indexing = "canonical_train"
    else:
        bank = torch.stack(rows, dim=0)
        valid_mask = torch.stack(valid_rows, dim=0)
        sample_ids = source_sample_ids if len(source_sample_ids) == n else None
        bank_indexing = "global_train"
    aug_names = MNIST_OPENMIX_BANK_AUG_NAMES if _is_mnist_family_dataset(dataset_name) else OPENMIX_BANK_AUG_NAMES
    payload = {
        "bank": bank,
        "valid_mask": valid_mask,
        "dataset": str(dataset_name),
        "num_samples": int(bank.size(0)),
        "num_source_samples": int(n),
        "bank_indexing": bank_indexing,
        "sample_ids": sample_ids,
        "max_grabcut": int(max_grabcut),
        "num_stochastic_versions": V,
        "num_aug_types": int(bank.size(1)),
        "bank_dtype": str(bank.dtype).replace("torch.", ""),
        "aug_names": list(aug_names[: int(bank.size(1))]),
        "grid_size": int(grid_size),
        "permutation_path": str(perm_path),
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
    return payload
