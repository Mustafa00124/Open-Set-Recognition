import os
import numpy as np
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets import MNIST, CIFAR10, CIFAR100, SVHN, FashionMNIST
from PIL import Image
import torchvision
import logging

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')

def mkdirs(dirpath):
    try:
        os.makedirs(dirpath)
    except Exception as _:
        pass

def accimage_loader(path):
    try:
        return Image.open(path).convert('RGB')
    except IOError:
        print(f"Error: Unable to load image at {path}")
        raise

def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')

def default_loader(path):
    from torchvision import get_image_backend
    if get_image_backend() == 'accimage':
        return accimage_loader(path)
    else:
        return pil_loader(path)

class MNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        # Don't pass transforms here - we'll apply them manually in __getitem__
        mnist_dataobj = datasets.MNIST(self.root, train=self.train, transform=None, target_transform=None, download=self.download)

        data = mnist_dataobj.data.numpy()
        target = np.array(mnist_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            # Convert numpy array to PIL Image before applying transforms
            img = Image.fromarray(img, mode='L')  # 'L' mode for grayscale
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class FashionMNIST_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        # Don't pass transforms here - we'll apply them manually in __getitem__
        fashion_mnist_dataobj = datasets.FashionMNIST(self.root, train=self.train, transform=None, target_transform=None, download=self.download)

        data = fashion_mnist_dataobj.data.numpy()
        target = np.array(fashion_mnist_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        if self.transform is not None:
            # Convert numpy array to PIL Image before applying transforms
            img = Image.fromarray(img, mode='L')  # 'L' mode for grayscale
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class CIFAR10_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR10(self.root, self.train, self.transform, self.target_transform, self.download)

        data = cifar_dataobj.data
        target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def truncate_channel(self, index):
        for i in range(index.shape[0]):
            gs_index = index[i]
            self.data[gs_index, :, :, 1] = 0.0
            self.data[gs_index, :, :, 2] = 0.0

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class SVHN_custom(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):
        if self.train is True:
            svhn_dataobj = SVHN(self.root, 'train', self.transform, self.target_transform, self.download)
            data = svhn_dataobj.data
            target = svhn_dataobj.labels
        else:
            svhn_dataobj = SVHN(self.root, 'test', self.transform, self.target_transform, self.download)
            data = svhn_dataobj.data
            target = svhn_dataobj.labels

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target


    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]

        img = Image.fromarray(np.transpose(img, (1, 2, 0)))

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)

class CIFAR100_truncated(data.Dataset):

    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None, download=False):

        self.root = root
        self.dataidxs = dataidxs
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        self.download = download

        self.data, self.target = self.__build_truncated_dataset__()

    def __build_truncated_dataset__(self):

        cifar_dataobj = CIFAR100(self.root, self.train, self.transform, self.target_transform, self.download)

        if torchvision.__version__ == '0.2.1':
            print(f"\n\n\nin if statement\n\n\n")
            if self.train:
                data, target = cifar_dataobj.train_data, np.array(cifar_dataobj.train_labels)
            else:
                data, target = cifar_dataobj.test_data, np.array(cifar_dataobj.test_labels)
        else:
            data = cifar_dataobj.data
            target = np.array(cifar_dataobj.targets)

        if self.dataidxs is not None:
            data = data[self.dataidxs]
            target = target[self.dataidxs]

        return data, target

    def __getitem__(self, index):

        img, target = self.data[index], self.target[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


class TinyImageNet_truncated(Dataset):
    def __init__(self, root, dataidxs=None, train=True, transform=None, target_transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        # Set image folder path
        subfolder = "train" if train else "val"
        self.dataset = datasets.ImageFolder(root=os.path.join(root, subfolder))

        # Full data and labels
        self.data = self.dataset.samples  # List of (image_path, label) tuples

        if dataidxs is not None:
            self.data = [self.data[i] for i in dataidxs]

    def __getitem__(self, index):
        img_path, target = self.data[index]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return len(self.data)


def _image_size_for_dataset(dataset):
    if dataset in ('svhn', 'cifar10', 'cifar100', 'tiny-imagenet'):
        return 32
    if dataset in ('mnist', 'fashion-mnist'):
        return 28
    return 32


def get_osr_centralized_loaders(dataset, datadir, known_classes, train_bs, test_bs, drop_last=False,
                                positive_aug=None, args=None):
    """
    Centralized OSR loaders: train only on known_classes, test on full test set.
    known_classes: list of original class indices (e.g. [0,1,2,3,4] for first 5 classes).
    Train labels are remapped to 0..len(known_classes)-1. Test labels stay original for evaluation.
    positive_aug: optional transform type for positive (known) samples from augmentations.positive_augmentations.get_transform.
      Use 'none' or None for dataset-default transforms only. Options: none, default, pytorch-cifar, ARPL, cgnl, cutout, rand-augment, openhybrid.
    args: optional namespace (e.g. from main) for get_transform(..., args=args) when using rand-augment.
    Returns: train_loader, test_loader, num_known_classes
    """
    known_classes = np.asarray(known_classes)
    class_to_idx = {int(c): i for i, c in enumerate(known_classes)}

    def target_transform_train(t):
        return class_to_idx[int(t)]

    use_positive_aug = positive_aug and str(positive_aug).lower() != 'none'
    if use_positive_aug:
        try:
            from augmentations.positive_augmentations import get_transform
        except ImportError:
            from positive_augmentations import get_transform
        image_size = _image_size_for_dataset(dataset)
        transform_train, transform_test = get_transform(
            positive_aug, image_size=image_size, args=args, dataset=dataset
        )
        if transform_train is None or transform_test is None:
            use_positive_aug = False
    if not use_positive_aug:
        transform_train = None
        transform_test = None

    if dataset == 'cifar10':
        dl_obj = CIFAR10_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        X_train, y_train, X_test, y_test, _, _ = load_cifar10_data(datadir)
    elif dataset == 'cifar100':
        dl_obj = CIFAR100_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
            ])
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    elif dataset == 'fashion-mnist':
        dl_obj = FashionMNIST_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        X_train, y_train, X_test, y_test, _, _ = load_fashion_mnist_data(datadir)
    elif dataset == 'mnist':
        dl_obj = MNIST_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            transform_test = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        X_train, y_train, X_test, y_test = load_mnist_data(datadir)
    elif dataset == 'svhn':
        dl_obj = SVHN_custom
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        X_train, y_train, X_test, y_test = load_svhn_data(datadir)
    elif dataset == 'tiny-imagenet':
        dl_obj = TinyImageNet_truncated
        if transform_train is None:
            transform_train = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4802, 0.4481, 0.3975], std=[0.2302, 0.2265, 0.2262])
            ])
            transform_test = transforms.Compose([
                transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4802, 0.4481, 0.3975], std=[0.2302, 0.2265, 0.2262])
            ])
        X_train, y_train, X_test, y_test, _, _ = load_tiny_imagenet_data(datadir)
    else:
        raise ValueError(f"Unsupported dataset for OSR: {dataset}")

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    train_mask = np.isin(y_train, known_classes)
    train_idxs = np.where(train_mask)[0]

    if dataset == 'tiny-imagenet':
        tiny_imagenet_path = os.path.join(datadir, "tiny-imagenet-200")
        train_ds = dl_obj(tiny_imagenet_path, dataidxs=train_idxs, train=True, transform=transform_train,
                          target_transform=target_transform_train)
        test_ds = dl_obj(tiny_imagenet_path, dataidxs=None, train=False, transform=transform_test)
    else:
        train_ds = dl_obj(
            datadir,
            dataidxs=train_idxs,
            train=True,
            transform=transform_train,
            target_transform=target_transform_train,
            download=False,
        )
        test_ds = dl_obj(
            datadir,
            dataidxs=None,
            train=False,
            transform=transform_test,
            target_transform=None,
            download=False,
        )

    train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=True, drop_last=drop_last)
    test_loader = DataLoader(test_ds, batch_size=test_bs, shuffle=False, drop_last=False)
    return train_loader, test_loader, len(known_classes)


def load_cifar10_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    print("Loading CIFAR10 data...")
    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)
    print("CIFAR10 data loaded.")
    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target
    return X_train, y_train, X_test, y_test, cifar10_train_ds, cifar10_test_ds


def load_cifar100_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    cifar100_train_ds = CIFAR100_truncated(datadir, train=True, download=True, transform=transform)
    cifar100_test_ds = CIFAR100_truncated(datadir, train=False, download=True, transform=transform)
    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target
    return (X_train, y_train, X_test, y_test)


def load_fashion_mnist_data(datadir):
    transform = transforms.Compose([
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Grayscale(3),  # Convert to 3 channels
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("Loading Fashion-MNIST data...")
    print(f"datadir: {datadir}")
    
    # Create the truncated dataset objects
    fashion_mnist_train_ds = FashionMNIST_truncated(root=datadir, train=True, download=True, transform=transform)
    fashion_mnist_test_ds = FashionMNIST_truncated(root=datadir, train=False, download=True, transform=transform)
    
    print("Fashion-MNIST data loaded.")

    # Extract the data and targets from the dataset objects
    X_train, y_train = fashion_mnist_train_ds.data, fashion_mnist_train_ds.target
    X_test, y_test = fashion_mnist_test_ds.data, fashion_mnist_test_ds.target

    return X_train, y_train, X_test, y_test, fashion_mnist_train_ds, fashion_mnist_test_ds


def load_mnist_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    print("Loading MNIST data...")
    print(f"datadir: {datadir}")
    # Create the truncated dataset objects
    mnist_train_ds = MNIST_truncated(root=datadir, train=True, download=True, transform=transform)
    mnist_test_ds = MNIST_truncated(root=datadir, train=False, download=True, transform=transform)
    
    print("MNIST data loaded.")

    # Extract the data and targets from the dataset objects
    X_train, y_train = mnist_train_ds.data, mnist_train_ds.target
    X_test, y_test = mnist_test_ds.data, mnist_test_ds.target

    return X_train, y_train, X_test, y_test

def load_svhn_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    svhn_train_ds = SVHN_custom(datadir, train=True, download=True, transform=transform)
    svhn_test_ds = SVHN_custom(datadir, train=False, download=True, transform=transform)
    X_train, y_train = svhn_train_ds.data, svhn_train_ds.target
    X_test, y_test = svhn_test_ds.data, svhn_test_ds.target
    return X_train, y_train, X_test, y_test

def load_tiny_imagenet_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])
    print("Loading TinyImageNet data...")
    print(f"datadir: {datadir}")
    
    # Create the correct path for tiny-imagenet-200
    tiny_imagenet_path = os.path.join(datadir, "tiny-imagenet-200")
    print(f"TinyImageNet path: {tiny_imagenet_path}")
    
    # Create the truncated dataset objects
    tiny_imagenet_train_ds = TinyImageNet_truncated(root=tiny_imagenet_path, train=True, transform=transform)
    tiny_imagenet_test_ds = TinyImageNet_truncated(root=tiny_imagenet_path, train=False, transform=transform)
    
    print("TinyImageNet data loaded.")

    # Extract the data and targets from the dataset objects
    # For TinyImageNet, we need to extract paths and labels from the samples
    train_samples = tiny_imagenet_train_ds.data
    test_samples = tiny_imagenet_test_ds.data
    
    # Extract labels from the samples (assuming they are (path, label) tuples)
    y_train = np.array([sample[1] for sample in train_samples])
    y_test = np.array([sample[1] for sample in test_samples])
    
    # For X_train and X_test, we'll use the indices since the actual images are loaded on-demand
    X_train = np.arange(len(train_samples))
    X_test = np.arange(len(test_samples))

    return X_train, y_train, X_test, y_test, tiny_imagenet_train_ds, tiny_imagenet_test_ds
