"""
Self-supervised learning utilities for SSL ablations.

Implemented SSL modes:
  - jigsaw: predict patch permutation id from shuffled images.
  - masked_prediction: reconstruct masked pixels from masked input.
  - contrastive: SimCLR-style NT-Xent on two RandAugment views.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms

try:
    from Baselines.custom_negatives import generate_shuffled_tensors, generate_permutations
    from Baselines.goodclosedset import get_transform
except ImportError:
    from custom_negatives import generate_shuffled_tensors, generate_permutations
    from goodclosedset import get_transform


SSL_METHODS = ("jigsaw", "masked_prediction", "contrastive")


def _unwrap_output(out):
    if isinstance(out, tuple):
        return out[-1]
    return out


def _encode_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "produce_feature"):
        return model.produce_feature(x)
    return _unwrap_output(model(x))


def _ensure_permutations(permutation_path: str, grid_size: int):
    p = torch.tensor([0])  # tiny op to ensure torch initialized before filesystem ops in some envs
    _ = p.item()
    if not torch.jit.is_scripting() and not torch.jit.is_tracing():
        try:
            open(permutation_path, "rb").close()
        except Exception:
            generate_permutations(grid_size=grid_size, save_path=permutation_path)


def _get_randaugment_pair(image_size: int, dataset: Optional[str], args=None):
    t_train, _ = get_transform("rand-augment", image_size=image_size, dataset=dataset, args=args)
    to_pil = transforms.ToPILImage()

    def _apply(x: torch.Tensor) -> torch.Tensor:
        out = []
        for i in range(x.size(0)):
            pil = to_pil(x[i].detach().cpu())
            out.append(t_train(pil))
        return torch.stack(out, dim=0).to(x.device)

    return _apply


def _nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    bsz = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # [2B, D]
    sim = torch.matmul(z, z.t()) / temperature

    mask = torch.eye(2 * bsz, dtype=torch.bool, device=sim.device)
    sim = sim.masked_fill(mask, float("-inf"))

    positives = torch.cat([torch.diag(sim, bsz), torch.diag(sim, -bsz)], dim=0)
    denom = torch.logsumexp(sim, dim=1)
    loss = -(positives - denom).mean()
    return loss


def _random_block_mask(x: torch.Tensor, mask_ratio: float = 0.4, block_size: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      x_masked: masked input
      mask: boolean mask of shape [B, C, H, W], True where masked
    """
    bsz, ch, h, w = x.shape
    gh = max(1, h // block_size)
    gw = max(1, w // block_size)
    n_blocks = gh * gw
    n_mask = max(1, int(mask_ratio * n_blocks))
    mask = torch.zeros((bsz, 1, h, w), dtype=torch.bool, device=x.device)

    for b in range(bsz):
        idx = torch.randperm(n_blocks, device=x.device)[:n_mask]
        for t in idx.tolist():
            gy = t // gw
            gx = t % gw
            y0 = gy * block_size
            x0 = gx * block_size
            y1 = min(h, y0 + block_size)
            x1 = min(w, x0 + block_size)
            mask[b, :, y0:y1, x0:x1] = True

    mask = mask.expand(-1, ch, -1, -1)
    x_masked = x.clone()
    x_masked[mask] = 0.0
    return x_masked, mask


@dataclass
class SSLPretrainConfig:
    method: str
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    temperature: float = 0.2
    grid_size: int = 2
    permutation_path: str = "permutations.pt"
    mask_ratio: float = 0.4
    mask_block_size: int = 4
    image_size: int = 32
    dataset: Optional[str] = None
    args: Optional[object] = None


def pretrain_ssl(
    model: nn.Module,
    train_loader,
    device: torch.device,
    cfg: SSLPretrainConfig,
) -> Tuple[nn.Module, Dict[str, nn.Module], List[Dict[str, float]]]:
    """
    Generic SSL pretraining loop for one SSL task.

    Returns:
      model: trained backbone
      heads: task-specific heads used during pretraining
      history: [{'epoch': int, 'loss': float}]
    """
    method = cfg.method.lower().strip()
    if method not in SSL_METHODS:
        raise ValueError(f"Unsupported SSL method: {cfg.method}. Expected one of {SSL_METHODS}.")

    model.to(device)
    model.train()
    heads: Dict[str, nn.Module] = {}

    feat_dim = int(getattr(model, "latent_dim", 128))

    if method == "jigsaw":
        _ensure_permutations(cfg.permutation_path, cfg.grid_size)
        perms = torch.load(cfg.permutation_path, map_location="cpu")
        n_perm = int(perms.shape[0])
        heads["jigsaw_head"] = nn.Linear(feat_dim, n_perm).to(device)
    elif method == "masked_prediction":
        # Predict pixel values in normalized tensor space (same size as input).
        heads["recon_head"] = nn.Linear(feat_dim, 3 * cfg.image_size * cfg.image_size).to(device)
    elif method == "contrastive":
        heads["projector"] = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, 128),
        ).to(device)

    params = list(model.parameters())
    for h in heads.values():
        params.extend(list(h.parameters()))
    optimizer = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    randaug = _get_randaugment_pair(cfg.image_size, cfg.dataset, cfg.args) if method == "contrastive" else None
    history: List[Dict[str, float]] = []

    for epoch in range(cfg.epochs):
        epoch_losses = []
        for batch in train_loader:
            x = batch[0].to(device)
            if x.size(0) < 2:
                continue
            optimizer.zero_grad()

            if method == "jigsaw":
                xj, perm_idx = generate_shuffled_tensors(x, grid_size=cfg.grid_size, path=cfg.permutation_path)
                feat = _encode_features(model, xj)
                logits = heads["jigsaw_head"](feat)
                loss = F.cross_entropy(logits, perm_idx.long())

            elif method == "masked_prediction":
                xm, mask = _random_block_mask(x, mask_ratio=cfg.mask_ratio, block_size=cfg.mask_block_size)
                feat = _encode_features(model, xm)
                pred = heads["recon_head"](feat).view_as(x)
                # Only reconstruct masked region.
                if mask.any():
                    loss = F.mse_loss(pred[mask], x[mask])
                else:
                    loss = F.mse_loss(pred, x)

            else:  # contrastive
                assert randaug is not None
                x1 = randaug(x)
                x2 = randaug(x)
                f1 = _encode_features(model, x1)
                f2 = _encode_features(model, x2)
                z1 = heads["projector"](f1)
                z2 = heads["projector"](f2)
                loss = _nt_xent_loss(z1, z2, temperature=cfg.temperature)

            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        mean_loss = float(sum(epoch_losses) / len(epoch_losses)) if epoch_losses else 0.0
        history.append({"epoch": epoch + 1, "loss": mean_loss})
        print(f"[SSL:{method}] Epoch {epoch + 1}/{cfg.epochs} loss={mean_loss:.4f}")

    return model, heads, history

