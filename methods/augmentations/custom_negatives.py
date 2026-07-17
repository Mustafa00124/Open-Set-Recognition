"""Custom image transformations and adversarial attacks for OSR negatives."""

import random
import math
import itertools
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEG_BANK_ROOT = PROJECT_ROOT / "data" / "openmix_neg_banks"


def _resolve_permutation_file(path):
    """Find a permutation bank locally or in the standard negative-bank directory."""
    p = Path(path)
    candidates = [p]
    if not p.is_absolute():
        candidates.append(NEG_BANK_ROOT / p.name)
    else:
        candidates.append(NEG_BANK_ROOT / p.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return p

def cut(x):
    """Randomly cuts and pastes a segment of the image."""
    x_gen = x.clone()
    half = x_gen.shape[2] // 2
    pl = random.randint(0, half - 1)
    pl2 = random.randint(0, half - 1)
    x_gen[:, :, pl:pl + half] = x_gen[:, :, pl2:pl2 + half]
    return x_gen

def rot(x):
    """Randomly rotates a part of the image."""
    x_gen = x.clone()
    half = x_gen.shape[1] // 2
    pl = random.randint(0, half - 1)
    rnd = random.randint(1, 3)
    rotated_patch = torch.rot90(x_gen[:, pl:pl + half, pl:pl + half], k=rnd, dims=(1, 2))
    x_gen[:, pl:pl + half, pl:pl + half] = rotated_patch
    return x_gen

def blur(x):
    """Applies Gaussian blur with a random odd kernel size."""
    sz = random.choice([3, 5, 7])  # Ensure the kernel size is always an odd number
    func = transforms.GaussianBlur(kernel_size=sz, sigma=(0.1, 2))
    return func(x)

def shuffle(x):
    """Randomly shuffles chunks of the image along height or width."""
    x_gen = x.clone()
    rnd = random.randint(0, 1)
    size = x_gen.shape[1]
    chunk_size = size // 4
    indices = list(range(0, size, chunk_size))
    chunks = [x_gen[:, i:i + chunk_size, :] for i in indices]
    random.shuffle(chunks)
    x_gen = torch.cat(chunks, dim=1) if rnd == 0 else torch.cat(chunks, dim=2)
    return x_gen

def paint(x):
    """Randomly paints parts of the image."""
    x_gen = x.clone()
    size = x_gen.shape[2]
    sq = 4
    pl = random.randint(sq, size - sq * 2)
    pl2 = random.randint(sq, size - sq - 1)
    rnd = random.randint(0, 1)

    if rnd == 0:
        for i in range(sq, size - sq):
            x_gen[:, i, pl:pl + sq] = x_gen[:, pl2, pl:pl + sq]
    elif rnd == 1:
        for i in range(sq, size - sq):
            x_gen[:, pl:pl + sq, i] = x_gen[:, pl:pl + sq, pl2]
    return x_gen

def project(x, original_x, epsilon, _type='linf'):
    """Project perturbed images back into the requested epsilon ball."""

    if _type == 'linf':
        max_x = original_x + epsilon
        min_x = original_x - epsilon

        x = torch.max(torch.min(x, max_x), min_x)

    elif _type == 'l2':
        dist = (x - original_x)

        dist = dist.view(x.shape[0], -1)

        dist_norm = torch.norm(dist, dim=1, keepdim=True)

        mask = (dist_norm > epsilon).unsqueeze(2).unsqueeze(3)

        dist = dist / dist_norm

        dist *= epsilon

        dist = dist.view(x.shape)

        x = (original_x + dist) * mask.float() + x * (1 - mask.float())

    else:
        raise NotImplementedError

    return x

class FastGradientSignUntargeted():
    def __init__(self, model, epsilon, alpha, min_val, max_val, max_iters, device='cpu', _type='linf'):
        """Configure an untargeted FGSM attack against a classifier."""
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.min_val = min_val
        self.max_val = max_val
        self.max_iters = max_iters
        self._type = _type
        self.device = device
        
    def perturb(self, original_images, labels, reduction4loss='mean', random_start=False):
        """Iteratively increase classification loss within the perturbation budget."""
        x = original_images.to(self.device)
        x.requires_grad = True 
        with torch.enable_grad():
            for _iter in range(self.max_iters):
                outputs = self.model(x)
                loss = F.cross_entropy(outputs, labels).to(self.device)
                grad_outputs = None
                grads = torch.autograd.grad(loss, x, grad_outputs=grad_outputs, 
                        only_inputs=True)[0]
                x.data += self.alpha * torch.sign(grads.data) 
                x = project(x, original_images, self.epsilon, self._type)
        return x
    


class FastGradientSignTargeted():
    def __init__(self, model, epsilon, alpha, min_val, max_val, max_iters, device='cpu', _type='linf'):
        """Configure a targeted FGSM attack against a classifier."""
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.min_val = min_val
        self.max_val = max_val
        self.max_iters = max_iters
        self._type = _type
        self.device = device

    def perturb(self, original_images, target_labels, reduction4loss='mean', random_start=False):
        """Move images toward their target labels within the perturbation budget."""
        x = original_images.to(self.device)
        x.requires_grad = True 

        with torch.enable_grad():
            for _iter in range(self.max_iters):
                outputs = self.model(x)
                
                # Targeted attack: maximize probability of the target class
                loss = -F.cross_entropy(outputs, target_labels).to(self.device)  # Negate loss for gradient ascent
                
                grads = torch.autograd.grad(loss, x, only_inputs=True)[0]
                x.data -= self.alpha * torch.sign(grads.data)  # Gradient descent (instead of ascent)

                # Project back to epsilon-ball
                x = project(x, original_images, self.epsilon, self._type)

        return x


class FGSMUntilPositive():
    """
    Targeted FGSM on negative samples: perturb until the model classifies each sample
    as the positive (source) class it was made from. Steps are adaptive per sample—
    we stop updating a sample once it is predicted as its source class. The resulting
    adversarial example is still labeled negative so the model learns it must remain
    "unknown" despite looking like the known class.
    """
    def __init__(self, model, epsilon, alpha, min_val=0.0, max_val=1.0, max_iters=100, device='cpu', _type='linf'):
        """Configure adaptive FGSM that stops once source classes are predicted."""
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.min_val = min_val
        self.max_val = max_val
        self.max_iters = max_iters
        self._type = _type
        self.device = device

    def perturb(self, original_images, source_labels):
        """
        original_images: [B, C, H, W] — negative samples (e.g. from cutpaste/shuffle).
        source_labels: [B] — the known-class label each sample was made from (1..k in OSR setup).
        Returns: perturbed images, each pushed until predicted as its source class or max_iters.
        """
        x = original_images.to(self.device).clone().detach()
        source_labels = source_labels.to(self.device)
        orig = original_images.to(self.device)
        B = x.size(0)
        # Mask: 1 = still need to update, 0 = already predicted as source
        active = torch.ones(B, dtype=torch.bool, device=self.device)

        for _iter in range(self.max_iters):
            if not active.any():
                break
            x_adv = x.clone().detach()
            x_adv.requires_grad = True
            with torch.enable_grad():
                outputs = self.model(x_adv)
                # Targeted: maximize logit of source class (minimize -CE)
                loss = -F.cross_entropy(outputs, source_labels, reduction='none')
                loss = (loss * active.float()).sum()
                if loss.requires_grad:
                    grads = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
                    # Only update active samples
                    step = self.alpha * torch.sign(grads)
                    step = step * active.view(B, 1, 1, 1).float()
                    x.data = x.data - step
            x = project(x, orig, self.epsilon, self._type)
            x = torch.clamp(x, self.min_val, self.max_val)

            with torch.no_grad():
                pred = self.model(x).argmax(dim=1)
                active = active & (pred != source_labels)

        return x


def generate_permutations(grid_size, num_permutations=1000, save_path=str(NEG_BANK_ROOT / 'permutations.pt')):
    """Generate and save non-identity permutations for image-grid shuffling."""
    num_patches = grid_size * grid_size
    print(f"Number of patches {num_patches}")
    max_permutations = math.factorial(num_patches)
    if num_permutations >= max_permutations:
        permutations = list(itertools.permutations(range(num_patches)))
        permutations = [perm for perm in permutations if perm != tuple(range(num_patches))]
    else:
        permutations = set()
        while len(permutations) < num_permutations:
            perm = tuple(np.random.permutation(num_patches))
            if perm != tuple(range(num_patches)):
                permutations.add(perm)
        permutations = list(permutations)
    permutation_tensor = torch.tensor(permutations[:num_permutations])
    print(f"number of permutations {len(permutations)}")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(permutation_tensor, save_path)
    print(f"Permutations saved to {save_path}")
    return len(permutations)


def generate_shuffled_tensors(tensor, grid_size=2, path=str(NEG_BANK_ROOT / 'permutations.pt')):
    """Shuffle each image's grid patches using a random saved permutation."""
    path = _resolve_permutation_file(path)
    predefined_permutations = torch.load(path, map_location=tensor.device)
    batch_size, channels, height, width = tensor.shape
    patch_h, patch_w = height // grid_size, width // grid_size
    num_patches = grid_size * grid_size
    patches = tensor.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(batch_size, num_patches, channels, patch_h, patch_w)
    perm_indices = torch.randint(0, len(predefined_permutations), (batch_size,), device=tensor.device)
    shuffled_images = []
    for i, perm_index in enumerate(perm_indices):
        perm = predefined_permutations[perm_index]
        shuffled_patches = patches[i][perm]
        shuffled_image = shuffled_patches.reshape(grid_size, grid_size, channels, patch_h, patch_w)
        shuffled_image = shuffled_image.permute(2, 0, 3, 1, 4).reshape(channels, height, width)
        shuffled_images.append(shuffled_image)
    shuffled_images = torch.stack(shuffled_images)
    return shuffled_images, perm_indices


def smooth_patch_edges(images, grid_size=2, blur_kernel_size=5):
    """Blur grid boundaries to soften seams in shuffled image batches."""
    batch_size, channels, height, width = images.shape
    patch_h, patch_w = height // grid_size, width // grid_size
    smoothed_images = images.clone()
    blur = transforms.GaussianBlur(kernel_size=(blur_kernel_size, blur_kernel_size))
    for b in range(batch_size):
        for i in range(1, grid_size):
            start_y = i * patch_h - blur_kernel_size // 2
            end_y = start_y + blur_kernel_size
            smoothed_images[b, :, start_y:end_y, :] = blur(smoothed_images[b, :, start_y:end_y, :])
            start_x = i * patch_w - blur_kernel_size // 2
            end_x = start_x + blur_kernel_size
            smoothed_images[b, :, :, start_x:end_x] = blur(smoothed_images[b, :, :, start_x:end_x])
    return smoothed_images
