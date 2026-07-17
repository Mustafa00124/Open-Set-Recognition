"""Positive image-augmentation policies and transform builders for OSR training."""

from torchvision import transforms
"""
https://github.com/hysts/pytorch_cutout
"""

import torch
import numpy as np

def cutout(mask_size, p, cutout_inside, mask_color=(0, 0, 0)):
    """Create a NumPy cutout transform with the requested masking policy."""
    mask_size_half = mask_size // 2
    offset = 1 if mask_size % 2 == 0 else 0

    def _cutout(image):
        """Mask one randomly placed square in an image when sampling succeeds."""
        image = np.asarray(image).copy()

        if np.random.random() > p:
            return image

        h, w = image.shape[:2]

        if cutout_inside:
            cxmin, cxmax = mask_size_half, w + offset - mask_size_half
            cymin, cymax = mask_size_half, h + offset - mask_size_half
        else:
            cxmin, cxmax = 0, w + offset
            cymin, cymax = 0, h + offset

        cx = np.random.randint(cxmin, cxmax)
        cy = np.random.randint(cymin, cymax)
        xmin = cx - mask_size_half
        ymin = cy - mask_size_half
        xmax = xmin + mask_size
        ymax = ymin + mask_size
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w, xmax)
        ymax = min(h, ymax)
        image[ymin:ymax, xmin:xmax] = mask_color
        return image

    return _cutout

def to_tensor():
    """Create a transform that converts NumPy images to CHW float tensors."""
    def _to_tensor(image):
        """Convert one grayscale or RGB NumPy image into a tensor."""
        if len(image.shape) == 3:
            return torch.from_numpy(
                image.transpose(2, 0, 1).astype(np.float32))
        else:
            return torch.from_numpy(image[None, :, :].astype(np.float32))

    return _to_tensor

def normalize(mean, std):
    """Create a NumPy normalization transform from channel statistics."""

    mean = np.array(mean)
    std = np.array(std)

    def _normalize(image):
        """Scale pixel values and normalize them channel-wise."""
        image = np.asarray(image).astype(np.float32) / 255.
        image = (image - mean) / std
        return image

    return _normalize


"""
https://github.com/ildoonet/pytorch-randaugment/blob/master/RandAugment/augmentations.py
"""

import random

import PIL, PIL.ImageOps, PIL.ImageEnhance, PIL.ImageDraw
import numpy as np
import torch
from PIL import Image


def ShearX(img, v):  # [-0.3, 0.3]
    """Shear a PIL image horizontally with a randomly chosen direction."""
    assert -0.3 <= v <= 0.3
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, PIL.Image.AFFINE, (1, v, 0, 0, 1, 0))


def ShearY(img, v):  # [-0.3, 0.3]
    """Shear a PIL image vertically with a randomly chosen direction."""
    assert -0.3 <= v <= 0.3
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, 0, v, 1, 0))


def TranslateX(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    """Translate a PIL image horizontally by a relative distance."""
    assert -0.45 <= v <= 0.45
    if random.random() > 0.5:
        v = -v
    v = v * img.size[0]
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, v, 0, 1, 0))


def TranslateXabs(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    """Translate a PIL image horizontally by a bounded pixel distance."""
    assert 0 <= v
    # Cap absolute translation to 25% of image width to avoid near-empty/black frames.
    v = min(float(v), 0.25 * float(img.size[0]))
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, v, 0, 1, 0))


def TranslateY(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    """Translate a PIL image vertically by a relative distance."""
    assert -0.45 <= v <= 0.45
    if random.random() > 0.5:
        v = -v
    v = v * img.size[1]
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, 0, 0, 1, v))


def TranslateYabs(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    """Translate a PIL image vertically by a bounded pixel distance."""
    assert 0 <= v
    # Cap absolute translation to 25% of image height to avoid near-empty/black frames.
    v = min(float(v), 0.25 * float(img.size[1]))
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, PIL.Image.AFFINE, (1, 0, 0, 0, 1, v))


def Rotate(img, v):  # [-30, 30]
    """Rotate a PIL image by a randomly signed angle."""
    assert -30 <= v <= 30
    if random.random() > 0.5:
        v = -v
    return img.rotate(v)


def AutoContrast(img, _):
    """Apply PIL automatic contrast correction."""
    return PIL.ImageOps.autocontrast(img)


def Invert(img, _):
    """Invert PIL image colors."""
    return PIL.ImageOps.invert(img)


def Equalize(img, _):
    """Equalize a PIL image histogram."""
    return PIL.ImageOps.equalize(img)


def Flip(img, _):  # not from the paper
    """Mirror a PIL image horizontally."""
    return PIL.ImageOps.mirror(img)


def Solarize(img, v):  # [0, 256]
    """Solarize a PIL image at the supplied threshold."""
    assert 0 <= v <= 256
    return PIL.ImageOps.solarize(img, v)


def SolarizeAdd(img, addition=0, threshold=128):
    """Increase pixel values before applying PIL solarization."""
    img_np = np.array(img).astype(np.int64)
    img_np = img_np + addition
    img_np = np.clip(img_np, 0, 255)
    img_np = img_np.astype(np.uint8)
    img = Image.fromarray(img_np)
    return PIL.ImageOps.solarize(img, threshold)


def Posterize(img, v):  # [4, 8]
    """Reduce a PIL image's color-bit depth."""
    v = int(v)
    v = max(1, v)
    return PIL.ImageOps.posterize(img, v)


def Contrast(img, v):  # [0.1,1.9]
    """Adjust PIL image contrast by a bounded enhancement factor."""
    assert 0.1 <= v <= 1.9
    return PIL.ImageEnhance.Contrast(img).enhance(v)


def Color(img, v):  # [0.1,1.9]
    """Adjust PIL image color saturation by a bounded factor."""
    assert 0.1 <= v <= 1.9
    return PIL.ImageEnhance.Color(img).enhance(v)


def Brightness(img, v):  # [0.1,1.9]
    """Adjust PIL image brightness by a bounded factor."""
    assert 0.1 <= v <= 1.9
    return PIL.ImageEnhance.Brightness(img).enhance(v)


def Sharpness(img, v):  # [0.1,1.9]
    """Adjust PIL image sharpness by a bounded factor."""
    assert 0.1 <= v <= 1.9
    return PIL.ImageEnhance.Sharpness(img).enhance(v)


def Cutout(img, v):  # [0, 60] => percentage: [0, 0.2]
    """Mask a square whose size is relative to the image width."""
    assert 0.0 <= v <= 0.2
    if v <= 0.:
        return img

    v = v * img.size[0]
    return CutoutAbs(img, v)


def CutoutAbs(img, v):  # [0, 60] => percentage: [0, 0.2]
    """Mask a square whose size is specified in pixels."""
    # assert 0 <= v <= 20
    if v < 0:
        return img
    w, h = img.size
    x0 = np.random.uniform(w)
    y0 = np.random.uniform(h)

    x0 = int(max(0, x0 - v / 2.))
    y0 = int(max(0, y0 - v / 2.))
    x1 = min(w, x0 + v)
    y1 = min(h, y0 + v)

    xy = (x0, y0, x1, y1)
    color = (125, 123, 114)
    # color = (0, 0, 0)
    img = img.copy()
    PIL.ImageDraw.Draw(img).rectangle(xy, color)
    return img


def SamplePairing(imgs):  # [0, 0.4]
    """Create an augmentation that blends with a random image from a pool."""
    def f(img1, v):
        """Blend one input image with a randomly selected pool image."""
        i = np.random.choice(len(imgs))
        img2 = PIL.Image.fromarray(imgs[i])
        return PIL.Image.blend(img1, img2, v)

    return f


def Identity(img, v):
    """Return an image unchanged."""
    return img


def augment_list():  # 16 oeprations and their ranges
    """Return the standard RandAugment operations and their magnitude ranges."""
    # https://github.com/google-research/uda/blob/master/image/randaugment/policies.py#L57
    # l = [
    #     (Identity, 0., 1.0),
    #     (ShearX, 0., 0.3),  # 0
    #     (ShearY, 0., 0.3),  # 1
    #     (TranslateX, 0., 0.33),  # 2
    #     (TranslateY, 0., 0.33),  # 3
    #     (Rotate, 0, 30),  # 4
    #     (AutoContrast, 0, 1),  # 5
    #     (Invert, 0, 1),  # 6
    #     (Equalize, 0, 1),  # 7
    #     (Solarize, 0, 110),  # 8
    #     (Posterize, 4, 8),  # 9
    #     # (Contrast, 0.1, 1.9),  # 10
    #     (Color, 0.1, 1.9),  # 11
    #     (Brightness, 0.1, 1.9),  # 12
    #     (Sharpness, 0.1, 1.9),  # 13
    #     # (Cutout, 0, 0.2),  # 14
    #     # (SamplePairing(imgs), 0, 0.4),  # 15
    # ]

    # https://github.com/tensorflow/tpu/blob/8462d083dd89489a79e3200bcc8d4063bf362186/models/official/efficientnet/autoaugment.py#L505
    l = [
        (AutoContrast, 0, 1),
        (Equalize, 0, 1),
        (Invert, 0, 1),
        (Rotate, 0, 30),
        (Posterize, 0, 4),
        (Solarize, 0, 256),
        (SolarizeAdd, 0, 110),
        (Color, 0.1, 1.9),
        (Contrast, 0.1, 1.9),
        (Brightness, 0.1, 1.9),
        (Sharpness, 0.1, 1.9),
        (ShearX, 0., 0.3),
        (ShearY, 0., 0.3),
        (CutoutAbs, 0, 40),
        (TranslateXabs, 0., 100),
        (TranslateYabs, 0., 100),
    ]

    return l

def augment_list_svhn():  # 16 oeprations and their ranges
    """Return the RandAugment operation set used for SVHN."""

    # https://github.com/tensorflow/tpu/blob/8462d083dd89489a79e3200bcc8d4063bf362186/models/official/efficientnet/autoaugment.py#L505
    l = [
        (AutoContrast, 0, 1),
        (Equalize, 0, 1),
        (Invert, 0, 1),
        (Posterize, 0, 4),
        (Solarize, 0, 256),
        (SolarizeAdd, 0, 110),
        (Color, 0.1, 1.9),
        (Contrast, 0.1, 1.9),
        (Brightness, 0.1, 1.9),
        (Sharpness, 0.1, 1.9),
        (ShearX, 0., 0.3),
        (ShearY, 0., 0.3),
        (CutoutAbs, 0, 40),
    ]

    return l


def augment_list_mnist_like():
    """Return an MNIST-safe RandAugment operation set with smaller cutouts."""
    l = augment_list_svhn()
    return [(op, minval, 14 if op is CutoutAbs else maxval) for op, minval, maxval in l]


class Lighting(object):
    """Lighting noise(AlexNet - style PCA - based noise)"""

    def __init__(self, alphastd, eigval, eigvec):
        """Store PCA parameters for AlexNet-style lighting noise."""
        self.alphastd = alphastd
        self.eigval = torch.Tensor(eigval)
        self.eigvec = torch.Tensor(eigvec)

    def __call__(self, img):
        """Add sampled PCA lighting noise to a tensor image."""
        if self.alphastd == 0:
            return img

        alpha = img.new().resize_(3).normal_(0, self.alphastd)
        rgb = self.eigvec.type_as(img).clone() \
            .mul(alpha.view(1, 3).expand(3, 3)) \
            .mul(self.eigval.view(1, 3).expand(3, 3)) \
            .sum(1).squeeze()

        return img.add(rgb.view(3, 1, 1).expand_as(img))


class CutoutDefault(object):
    """
    Reference : https://github.com/quark0/darts/blob/master/cnn/utils.py
    """
    def __init__(self, length):
        """Store the side length of the tensor cutout region."""
        self.length = length

    def __call__(self, img):
        """Mask a random square region in a tensor image."""
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        y = np.random.randint(h)
        x = np.random.randint(w)

        y1 = np.clip(y - self.length // 2, 0, h)
        y2 = np.clip(y + self.length // 2, 0, h)
        x1 = np.clip(x - self.length // 2, 0, w)
        x2 = np.clip(x + self.length // 2, 0, w)

        mask[y1: y2, x1: x2] = 0.
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img *= mask
        return img


class RandAugment:
    def __init__(self, n, m, args=None):
        """Configure how many RandAugment operations to apply and at what magnitude."""
        self.n = n      # [1, 2]
        self.m = m      # [0...30]

        if args is None:
            self.augment_list = augment_list()

        elif str(getattr(args, "dataset", "")).lower() == 'svhn':
            self.augment_list = augment_list_svhn()
        elif str(getattr(args, "dataset", "")).lower() in ('mnist', 'mnist-emnist', 'emnist'):
            self.augment_list = augment_list_mnist_like()

        else:
            self.augment_list = augment_list()

    def __call__(self, img):
        """Apply randomly selected augmentation operations to an image."""
        ops = random.choices(self.augment_list, k=self.n)
        for op, minval, maxval in ops:
            val = (float(self.m) / 30) * float(maxval - minval) + minval
            img = op(img, val)

        return img


class PositivePrimitiveAugment:
    """Single-operation positive augmentations for positive ablation runs."""

    def __init__(self, ops, magnitude=9):
        """Store a curated set of primitive positive augmentations."""
        self.ops = tuple(ops)
        self.magnitude = magnitude

    def __call__(self, img):
        """Apply every configured primitive augmentation to an image."""
        mag = float(self.magnitude) / 30.0
        for op in self.ops:
            if op == "rotate":
                img = Rotate(img, mag * 30.0)
            elif op == "translate-x":
                img = TranslateXabs(img, mag * 100.0)
            elif op == "translate-y":
                img = TranslateYabs(img, mag * 100.0)
            elif op == "autocontrast":
                img = AutoContrast(img, 0)
            elif op == "equalize":
                img = Equalize(img, 0)
            elif op == "invert":
                img = Invert(img, 0)
            elif op == "posterize":
                img = Posterize(img, mag * 4.0)
            elif op == "solarize":
                img = Solarize(img, mag * 256.0)
            elif op == "solarize-add":
                img = SolarizeAdd(img, mag * 110.0)
            elif op == "color":
                img = Color(img, 0.1 + mag * 1.8)
            elif op == "contrast":
                img = Contrast(img, 0.1 + mag * 1.8)
            elif op == "brightness":
                img = Brightness(img, 0.1 + mag * 1.8)
            elif op == "sharpness":
                img = Sharpness(img, 0.1 + mag * 1.8)
            elif op == "shear-x":
                img = ShearX(img, mag * 0.3)
            elif op == "shear-y":
                img = ShearY(img, mag * 0.3)
            elif op == "cutout-abs":
                img = CutoutAbs(img, mag * 40.0)
            elif op == "cutout-small":
                img = CutoutAbs(img, mag * 14.0)
            else:
                raise ValueError(f"Unknown positive primitive op: {op}")
        return img


class CuratedPositiveRandAugment:
    """Random one-of curated positive augmentations for MNIST-family OSR."""

    OP_SETS = {
        "v2": (
            "rotate",
            "equalize",
            "solarize",
            "sharpness",
            "cutout-small",
            "autocontrast",
            "color",
        ),
        "v3": (
            "rotate",
            "equalize",
            "solarize",
            "sharpness",
            "autocontrast",
        ),
        "v4": (
            "rotate",
            "cutout-small",
            "sharpness",
        ),
        "v5": (
            "equalize",
            "solarize",
            "autocontrast",
            "color",
            "sharpness",
        ),
    }

    def __init__(self, magnitude=9, variant="v2"):
        """Configure one curated RandAugment variant and its magnitude."""
        self.magnitude = magnitude
        self.variant = str(variant or "v2").lower()
        if self.variant not in self.OP_SETS:
            raise ValueError(f"Unknown curated positive RandAugment variant: {variant}")
        self.ops = self.OP_SETS[self.variant]

    def __call__(self, img):
        """Apply one randomly selected augmentation from the curated variant."""
        return PositivePrimitiveAugment((random.choice(self.ops),), magnitude=self.magnitude)(img)


def _rgb_mean_std_for_transform(dataset):
    """Dataset RGB mean/std for ``get_transform`` (non-grayscale)."""
    d = (dataset or "cifar10").lower()
    if d == "cifar100":
        return (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
    if d == "imagenet":
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)


def get_transform(transform_type='default', image_size=32, args=None, dataset=None):
    """
    Return (train_transform, test_transform) for positive (known) samples.
    transform_type: 'none' | 'default' | 'pytorch-cifar' | 'ARPL' | 'cgnl' | 'cutout' | 'rand-augment' | 'rand-augment-v2/3/4/5' | 'openhybrid'.
    'none': no augmentation (caller should use dataset-default transforms).
    dataset: optional dataset name ('mnist', 'fashion-mnist', 'cifar10', 'cifar100', ...). For mnist/fashion-mnist,
      pipelines that use 3-channel normalize get Grayscale(3) prepended and (0.5,0.5,0.5) mean/std.
      Use ``cifar100`` for CIFAR-100 RGB normalization (e.g. hybrid ``cifar10-100`` test split).
    """
    if transform_type is None or transform_type == 'none':
        return (None, None)

    dataset_key = str(dataset or "").lower()
    is_grayscale = dataset_key in ('mnist', 'mnist-emnist', 'emnist', 'fashion-mnist')
    digit_like = dataset_key in ('mnist', 'mnist-emnist', 'emnist')
    # For grayscale datasets, use 3-channel conversion and generic normalize so output matches model expectation (3, H, W)
    mean_3ch = (0.5, 0.5, 0.5)
    std_3ch = (0.5, 0.5, 0.5)

    if transform_type == 'default':

        mean = list(mean_3ch)
        std = list(std_3ch)
        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.append(transforms.Resize((image_size, image_size)))
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip(p=0.5))
        train_list.extend([
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        train_transform = transforms.Compose(train_list)
        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        test_transform = transforms.Compose(test_list)

    elif transform_type == 'pytorch-cifar':

        mean = mean_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[0]
        std = std_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[1]
        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.append(transforms.RandomCrop(image_size, padding=4))
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        train_transform = transforms.Compose(train_list)
        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        test_transform = transforms.Compose(test_list)

    elif transform_type == 'ARPL':

        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=4),
        ])
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.append(transforms.ToTensor())
        train_transform = transforms.Compose(train_list)
        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        test_transform = transforms.Compose(test_list)

    elif transform_type == 'cgnl':

        base_size = int((512 / 448) * image_size)
        mean = list(mean_3ch) if is_grayscale else [0.485, 0.456, 0.406]
        std = list(std_3ch) if is_grayscale else [0.229, 0.224, 0.225]
        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.append(transforms.RandomResizedCrop(size=image_size, scale=(0.08, 1.25)))
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        train_transform = transforms.Compose(train_list)
        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize(base_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        test_transform = transforms.Compose(test_list)

    elif transform_type == 'cutout':

        if is_grayscale:
            mean = np.array(mean_3ch)
            std = np.array(std_3ch)
        elif str(dataset).lower() == "cifar100":
            mean = np.array([0.5071, 0.4865, 0.4409])
            std = np.array([0.2673, 0.2564, 0.2762])
        else:
            mean = np.array([0.4914, 0.4822, 0.4465])
            std = np.array([0.2470, 0.2435, 0.2616])
        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.append(transforms.RandomCrop(image_size, padding=4))
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.extend([
            normalize(mean, std),
            cutout(mask_size=int(image_size / 2),
                   p=1,
                   cutout_inside=False),
            to_tensor(),
        ])
        train_transform = transforms.Compose(train_list)
        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose(test_list)

    elif transform_type == 'rand-augment':

        mean = mean_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[0]
        std = std_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[1]

        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=4),
        ])
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        train_transform = transforms.Compose(train_list)
        train_transform.transforms.insert(1 if is_grayscale else 0, RandAugment(1, 9, args=args))

        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        test_transform = transforms.Compose(test_list)
    elif transform_type in ('rand-augment-v2', 'rand-augment-v3', 'rand-augment-v4', 'rand-augment-v5'):

        mean = mean_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[0]
        std = std_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[1]

        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.extend([
            transforms.Resize((image_size, image_size)),
            CuratedPositiveRandAugment(magnitude=9, variant=transform_type.rsplit("-", 1)[-1]),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        train_transform = transforms.Compose(train_list)

        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        test_transform = transforms.Compose(test_list)
    elif transform_type in (
        'rotate',
        'translate-x',
        'translate-y',
        'translate',
        'rotate-translate',
        'autocontrast',
        'equalize',
        'invert',
        'posterize',
        'solarize',
        'solarize-add',
        'color',
        'contrast',
        'brightness',
        'sharpness',
        'shear',
        'shear-x',
        'shear-y',
        'cutout-abs',
        'cutout-small',
    ):

        mean = mean_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[0]
        std = std_3ch if is_grayscale else _rgb_mean_std_for_transform(dataset)[1]
        op_map = {
            'rotate': ('rotate',),
            'translate-x': ('translate-x',),
            'translate-y': ('translate-y',),
            'translate': ('translate-x', 'translate-y'),
            'rotate-translate': ('rotate', 'translate-x', 'translate-y'),
            'autocontrast': ('autocontrast',),
            'equalize': ('equalize',),
            'invert': ('invert',),
            'posterize': ('posterize',),
            'solarize': ('solarize',),
            'solarize-add': ('solarize-add',),
            'color': ('color',),
            'contrast': ('contrast',),
            'brightness': ('brightness',),
            'sharpness': ('sharpness',),
            'shear': ('shear-x', 'shear-y'),
            'shear-x': ('shear-x',),
            'shear-y': ('shear-y',),
            'cutout-abs': ('cutout-abs',),
            'cutout-small': ('cutout-small',),
        }
        train_list = []
        if is_grayscale:
            train_list.append(transforms.Grayscale(num_output_channels=3))
        train_list.extend([
            transforms.Resize((image_size, image_size)),
            PositivePrimitiveAugment(op_map[transform_type], magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        train_transform = transforms.Compose(train_list)

        test_list = []
        if is_grayscale:
            test_list.append(transforms.Grayscale(num_output_channels=3))
        test_list.extend([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        test_transform = transforms.Compose(test_list)
    elif transform_type == 'openhybrid':

        train_list = [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=4, padding_mode='reflect'),
        ]
        if not digit_like:
            train_list.append(transforms.RandomHorizontalFlip())
        train_list.append(transforms.ToTensor())
        train_transform = transforms.Compose(train_list)

        test_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    else:
        raise NotImplementedError(
            f"Unknown transform_type '{transform_type}'. "
            "Use one of: none, default, pytorch-cifar, ARPL, cgnl, cutout, rand-augment, rand-augment-v2/3/4/5, "
            "rotate, translate-x, translate-y, translate, rotate-translate, autocontrast, equalize, invert, "
            "posterize, solarize, solarize-add, color, contrast, brightness, sharpness, shear, shear-x, shear-y, "
            "cutout-abs, cutout-small, openhybrid."
        )

    return (train_transform, test_transform)
