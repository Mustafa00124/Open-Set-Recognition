"""
Models for the OSR experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import torchvision, but make it optional
try:
    import torchvision.models as models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    print("Warning: torchvision not available. Some models may not work.")



class SimpleCNN(nn.Module):
    """1 conv layer + pool + FC. Ablation baseline. 3x3 conv (same padding); spatial downsample via pool only."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1, dropout=0.0, use_batchnorm=True):
        super(SimpleCNN, self).__init__()
        use_batchnorm = bool(use_batchnorm)
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(n_kernels) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.dropout(self.produce_feature(x)))

    def _conv_param_modules(self):
        return [self.conv1, self.bn1]

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class SimpleCNN2(nn.Module):
    """2 conv layers + pool each + FC. 3x3 convs (same padding); spatial downsample via pool only."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=500, out_dim=1, dropout=0.0, use_batchnorm=True):
        super(SimpleCNN2, self).__init__()
        use_batchnorm = bool(use_batchnorm)
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(n_kernels) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(n_kernels, 2 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * n_kernels) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(dummy_input))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn3 = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.shape[0], -1)
        x = F.relu(self.bn3(self.fc1(x)))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        out = self.classifier(self.dropout(x))
        return out

    def _conv_param_modules(self):
        return [self.conv1, self.bn1, self.conv2, self.bn2]

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn3]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn3]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class SimpleCNN3(nn.Module):
    """3 conv layers + pool each + FC. Wider than legacy (1,2,4)*n_k: uses (1,3,6)*n_k. 3x3 same padding; pool downsamples."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1, dropout=0.0, use_batchnorm=True):
        super(SimpleCNN3, self).__init__()
        use_batchnorm = bool(use_batchnorm)
        c1, c2, c3 = n_kernels, 3 * n_kernels, 6 * n_kernels
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(c1) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(c2) if use_batchnorm else nn.Identity()
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(c3) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.dropout(self.produce_feature(x)))

    def _conv_param_modules(self):
        return [self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3]

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class SimpleCNN4(nn.Module):
    """4 conv layers + pool each + FC. Wider than SimpleCNN3 at depth: (1,3,8,16)*n_k. 3x3 same padding; pool downsamples."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1, dropout=0.0, use_batchnorm=True):
        super(SimpleCNN4, self).__init__()
        use_batchnorm = bool(use_batchnorm)
        c1, c2, c3, c4 = n_kernels, 3 * n_kernels, 8 * n_kernels, 16 * n_kernels
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(c1) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(c2) if use_batchnorm else nn.Identity()
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(c3) if use_batchnorm else nn.Identity()
        self.conv4 = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(c4) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            x = self.pool(F.relu(self.bn4(self.conv4(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.dropout(self.produce_feature(x)))

    def _conv_param_modules(self):
        return [self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3, self.conv4, self.bn4]

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class SimpleCNN5(nn.Module):
    """5 conv layers: 4 with pool, last 3x3 conv (no pool) + FC. Widest tier: (1,3,8,16,32)*n_k. Same padding; pool downsamples."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1, dropout=0.0, use_batchnorm=True):
        super(SimpleCNN5, self).__init__()
        use_batchnorm = bool(use_batchnorm)
        c1, c2, c3, c4, c5 = n_kernels, 3 * n_kernels, 8 * n_kernels, 16 * n_kernels, 32 * n_kernels
        self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(c1) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(c2) if use_batchnorm else nn.Identity()
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(c3) if use_batchnorm else nn.Identity()
        self.conv4 = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(c4) if use_batchnorm else nn.Identity()
        self.conv5 = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(c5) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        # Dummy forward for flattened_size: batch=1 and spatial 1x1 at bn5 would fail BatchNorm in training mode.
        with torch.no_grad():
            was_training = self.training
            self.eval()
            try:
                x = torch.zeros(1, in_channels, input_size, input_size)
                x = self.pool(F.relu(self.bn1(self.conv1(x))))
                x = self.pool(F.relu(self.bn2(self.conv2(x))))
                x = self.pool(F.relu(self.bn3(self.conv3(x))))
                x = self.pool(F.relu(self.bn4(self.conv4(x))))
                x = F.relu(self.bn5(self.conv5(x)))
                flattened_size = x.view(1, -1).size(1)
            finally:
                self.train(was_training)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = F.relu(self.bn5(self.conv5(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.dropout(self.produce_feature(x)))

    def _conv_param_modules(self):
        return [self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3, self.conv4, self.bn4, self.conv5, self.bn5]

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class _SimpleCNNImageNetBase(nn.Module):
    """SimpleCNN-family ImageNet variant with bounded FC size via adaptive pooling."""

    conv_channels: tuple[int, ...] = ()
    pool_after: tuple[bool, ...] = ()

    def __init__(self, in_channels=3, input_size=64, n_kernels=16, out_dim=1, dropout=0.0, use_batchnorm=True):
        super().__init__()
        use_batchnorm = bool(use_batchnorm)
        self.pool = nn.MaxPool2d(2, 2)
        self.final_pool = nn.AdaptiveAvgPool2d((4, 4))
        convs = []
        bns = []
        c_in = in_channels
        for mult in self.conv_channels:
            c_out = int(mult * n_kernels)
            convs.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1))
            bns.append(nn.BatchNorm2d(c_out) if use_batchnorm else nn.Identity())
            c_in = c_out
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        with torch.no_grad():
            was_training = self.training
            self.eval()
            try:
                x = torch.zeros(1, in_channels, input_size, input_size)
                x = self._features(x)
                flattened_size = x.view(1, -1).size(1)
            finally:
                self.train(was_training)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim
        self.use_batchnorm = use_batchnorm

    @property
    def conv1(self):
        return self.convs[0]

    @property
    def bn1(self):
        return self.bns[0]

    @property
    def conv2(self):
        return self.convs[1]

    @property
    def bn2(self):
        return self.bns[1]

    @property
    def conv3(self):
        return self.convs[2]

    @property
    def bn3(self):
        return self.bns[2]

    @property
    def conv4(self):
        return self.convs[3]

    @property
    def bn4(self):
        return self.bns[3]

    @property
    def conv5(self):
        return self.convs[4]

    @property
    def bn5(self):
        return self.bns[4]

    def _features(self, x):
        for conv, bn, do_pool in zip(self.convs, self.bns, self.pool_after):
            x = F.relu(bn(conv(x)))
            if do_pool:
                x = self.pool(x)
        return self.final_pool(x)

    def produce_feature(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.dropout(self.produce_feature(x)))

    def _conv_param_modules(self):
        return list(self.convs) + list(self.bns)

    def freeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = False
        print("Feature extractor frozen.")

    def unfreeze_feature_extractor(self):
        for m in self._conv_param_modules() + [self.fc1, self.bn_fc]:
            for p in m.parameters():
                p.requires_grad = True
        print("Feature extractor unfrozen.")

    def freeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = False
        print("Conv layers frozen.")

    def unfreeze_conv_layers(self):
        for m in self._conv_param_modules():
            for p in m.parameters():
                p.requires_grad = True
        print("Conv layers unfrozen.")

    def freeze_all_layers(self):
        self.freeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = False
        print("All layers frozen.")

    def unfreeze_all_layers(self):
        self.unfreeze_feature_extractor()
        for p in self.classifier.parameters():
            p.requires_grad = True
        print("All layers unfrozen.")


class SimpleCNNImageNet(_SimpleCNNImageNetBase):
    conv_channels = (1,)
    pool_after = (True,)


class SimpleCNN2ImageNet(_SimpleCNNImageNetBase):
    conv_channels = (1, 2)
    pool_after = (True, True)


class SimpleCNN3ImageNet(_SimpleCNNImageNetBase):
    conv_channels = (1, 3, 6)
    pool_after = (True, True, True)


class SimpleCNN4ImageNet(_SimpleCNNImageNetBase):
    conv_channels = (1, 3, 8, 16)
    pool_after = (True, True, True, True)


class SimpleCNN5ImageNet(_SimpleCNNImageNetBase):
    conv_channels = (1, 3, 8, 16, 32)
    pool_after = (True, True, True, True, False)


_VGG_CFG = {
    # Keys match torchvision naming: A=VGG11, B=VGG13, D=VGG16
    "A": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "B": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "D": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
}


def _vgg_bn_cfg_for_key(cfg_key: str, input_size: int):
    """
    Full VGG stacks use five MaxPools; the last maps 2x2 -> 1x1 for 32x32 inputs.
    For 28x28 (MNIST / Fashion-MNIST), the feature map can be 1x1 before that pool,
    so the final MaxPool would produce an empty tensor — drop it.
    """
    cfg = list(_VGG_CFG[cfg_key])
    if int(input_size) < 32 and cfg and cfg[-1] == "M":
        cfg = cfg[:-1]
    return cfg


def _vgg_make_layers(cfg, in_channels=3, batch_norm=True):
    layers = []
    c_in = in_channels
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv2d = nn.Conv2d(c_in, v, kernel_size=3, padding=1)
            if batch_norm:
                layers.extend([conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, nn.ReLU(inplace=True)])
            c_in = v
    return nn.Sequential(*layers)


def _vgg_bn_head(in_channels, input_size, cfg_key, out_dim, dropout=0.0):
    """Shared VGG-BN trunk + FC head (512-d penultimate), used by VGG11/13/16 BN."""
    features = _vgg_make_layers(_vgg_bn_cfg_for_key(cfg_key, input_size), in_channels=in_channels, batch_norm=True)
    with torch.no_grad():
        was_training = features.training
        features.eval()
        try:
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            feat = features(dummy)
            feat_flat = feat.view(1, -1).size(1)
        finally:
            features.train(was_training)
    fc1 = nn.Linear(feat_flat, 512)
    fc2 = nn.Linear(512, 512)
    classifier = nn.Linear(512, out_dim)
    dropout = nn.Dropout(float(dropout))
    return features, fc1, fc2, classifier, dropout


class VGG11BN(nn.Module):
    """VGG11 with batch norm (CIFAR-style small images; see _vgg_bn_cfg_for_key)."""

    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.features, self.fc1, self.fc2, self.classifier, self.dropout = _vgg_bn_head(
            in_channels, input_size, "A", out_dim, dropout=dropout
        )
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 512

    def produce_feature(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x), inplace=True))
        x = self.dropout(F.relu(self.fc2(x), inplace=True))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        return self.classifier(x)


class VGG13BN(nn.Module):
    """VGG13 with batch norm (CIFAR-style small images; see _vgg_bn_cfg_for_key)."""

    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.features, self.fc1, self.fc2, self.classifier, self.dropout = _vgg_bn_head(
            in_channels, input_size, "B", out_dim, dropout=dropout
        )
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 512

    def produce_feature(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x), inplace=True))
        x = self.dropout(F.relu(self.fc2(x), inplace=True))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        return self.classifier(x)


class VGG16BN(nn.Module):
    """VGG16 with batch norm, adapted for 32x32 inputs (28x28 uses one fewer final pool; see _vgg_bn_cfg_for_key)."""
    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.features, self.fc1, self.fc2, self.classifier, self.dropout = _vgg_bn_head(
            in_channels, input_size, "D", out_dim, dropout=dropout
        )
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 512

    def produce_feature(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x), inplace=True))
        x = self.dropout(F.relu(self.fc2(x), inplace=True))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        return self.classifier(x)


class _ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class ResNet18Custom(nn.Module):
    """CIFAR-style ResNet18 (3x3 stem, no initial maxpool)."""
    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.classifier = nn.Linear(512, out_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 512

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_ResNetBasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def produce_feature(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return out

    def forward(self, x):
        out = self.produce_feature(x)
        return self.classifier(self.dropout(out))


class ResNet34Custom(nn.Module):
    """CIFAR-style ResNet34 (3x3 stem, no initial maxpool; layers [3,4,6,3])."""

    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.classifier = nn.Linear(512, out_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 512

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_ResNetBasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def produce_feature(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return out

    def forward(self, x):
        out = self.produce_feature(x)
        return self.classifier(self.dropout(out))


class _ResNetBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class ResNet50Custom(nn.Module):
    """CIFAR-style ResNet50 (3x3 stem; [3,4,6,3] Bottleneck blocks, 2048-d penultimate)."""

    def __init__(self, in_channels=3, input_size=32, out_dim=10, dropout=0.0):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(_ResNetBottleneck, 64, 3, stride=1)
        self.layer2 = self._make_layer(_ResNetBottleneck, 128, 4, stride=2)
        self.layer3 = self._make_layer(_ResNetBottleneck, 256, 6, stride=2)
        self.layer4 = self._make_layer(_ResNetBottleneck, 512, 3, stride=2)
        feat_dim = 512 * _ResNetBottleneck.expansion
        self.classifier = nn.Linear(feat_dim, out_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = feat_dim

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, stride=s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def produce_feature(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return out

    def forward(self, x):
        out = self.produce_feature(x)
        return self.classifier(self.dropout(out))


__all__ = [
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "SimpleCNNImageNet",
    "SimpleCNN2ImageNet",
    "SimpleCNN3ImageNet",
    "SimpleCNN4ImageNet",
    "SimpleCNN5ImageNet",
    "VGG11BN",
    "VGG13BN",
    "VGG16BN",
    "ResNet18Custom",
    "ResNet34Custom",
    "ResNet50Custom",
]
