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
    """1 conv layer + pool + FC. Ablation baseline."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(n_kernels)
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.produce_feature(x))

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
    """2 conv layers + pool each + FC. Same as original SimpleCNN2."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=500, out_dim=1):
        super(SimpleCNN2, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(n_kernels)
        self.conv2 = nn.Conv2d(n_kernels, 2 * n_kernels, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(2 * n_kernels)
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(dummy_input))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn3 = nn.BatchNorm1d(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.shape[0], -1)
        x = F.relu(self.bn3(self.fc1(x)))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        out = self.classifier(x)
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
    """3 conv layers + pool each + FC."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1):
        super(SimpleCNN3, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(n_kernels)
        self.conv2 = nn.Conv2d(n_kernels, 2 * n_kernels, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(2 * n_kernels)
        self.conv3 = nn.Conv2d(2 * n_kernels, 4 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(4 * n_kernels)
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.produce_feature(x))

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
    """4 conv layers + pool each + FC."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1):
        super(SimpleCNN4, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(n_kernels)
        self.conv2 = nn.Conv2d(n_kernels, 2 * n_kernels, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(2 * n_kernels)
        self.conv3 = nn.Conv2d(2 * n_kernels, 4 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(4 * n_kernels)
        self.conv4 = nn.Conv2d(4 * n_kernels, 8 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(8 * n_kernels)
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
        self.bn_fc = nn.BatchNorm1d(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn_fc(self.fc1(x)))
        return x

    def forward(self, x):
        return self.classifier(self.produce_feature(x))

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
    """5 conv layers: 4 with pool, last 1x1 conv (no pool) + FC."""
    def __init__(self, in_channels=3, input_size=32, n_kernels=16, out_dim=1):
        super(SimpleCNN5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, n_kernels, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(n_kernels)
        self.conv2 = nn.Conv2d(n_kernels, 2 * n_kernels, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(2 * n_kernels)
        self.conv3 = nn.Conv2d(2 * n_kernels, 4 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(4 * n_kernels)
        self.conv4 = nn.Conv2d(4 * n_kernels, 8 * n_kernels, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(8 * n_kernels)
        self.conv5 = nn.Conv2d(8 * n_kernels, 16 * n_kernels, kernel_size=1, stride=1, padding=0)
        self.bn5 = nn.BatchNorm2d(16 * n_kernels)
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            x = self.pool(F.relu(self.bn4(self.conv4(x))))
            x = F.relu(self.bn5(self.conv5(x)))
            flattened_size = x.view(1, -1).size(1)
        self.latent_dim = 120
        self.fc1 = nn.Linear(flattened_size, self.latent_dim)
        self.bn_fc = nn.BatchNorm1d(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, out_dim)
        self.size = input_size
        self.channels = in_channels
        self.n_kernels = n_kernels
        self.out_dim = out_dim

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
        return self.classifier(self.produce_feature(x))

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


class LeNet5(nn.Module):
    """LeNet-5 architecture adapted for both 28x28 and 32x32 inputs"""
    def __init__(self, in_channels=3, input_size=32, out_dim=10):
        super(LeNet5, self).__init__()
        
        # Calculate sizes after convolutions and pooling
        conv1_out = (input_size - 5 + 2) // 1 + 1  # 30 for 32x32, 26 for 28x28
        pool1_out = conv1_out // 2  # 15 for 32x32, 13 for 28x28
        conv2_out = (pool1_out - 5 + 2) // 1 + 1  # 13 for 32x32, 11 for 28x28
        pool2_out = conv2_out // 2  # 6 for 32x32, 5 for 28x28
        
        self.features = nn.Sequential(
            # Layer 1: Conv + Pool
            nn.Conv2d(in_channels, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 2: Conv + Pool
            nn.Conv2d(6, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Calculate final feature size dynamically
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, input_size, input_size)
            dummy_output = self.features(dummy_input)
            feature_size = dummy_output.view(1, -1).size(1)
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Linear(feature_size, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, out_dim)
        )
        
        # Store attributes for compatibility
        self.size = input_size
        self.channels = in_channels
        self.out_dim = out_dim
        self.latent_dim = 84

    def produce_feature(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        # Return features before the final classifier layer
        x = self.classifier[:-1](x)  # All except the last layer
        return x

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class AlexNetStyleCNN(nn.Module):
    """
    AlexNet-style CNN adapted for 32x32 inputs:
      - 5 conv layers (≤128 channels)
      - Pools after conv1, conv2, conv5
      - AdaptiveAvgPool to 4x4 (no upsampling)
      - Small 3-layer classifier: 2048->256->128->num_classes
      - Light dropout
    """
    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        input_size: int = 32,
        dropout1: float = 0.10,
        dropout2: float = 0.10,
    ):
        super().__init__()
        Conv = nn.Conv2d

        # --- Feature extractor (5 convs, ≤128 ch) ---
        self.features = nn.Sequential(
            # Conv1: 3 -> 64, 5x5, s1, p2  -> 32x32
            Conv(in_channels, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),            # 16x16

            # Conv2: 64 -> 96, 3x3, s1, p1 -> 16x16
            Conv(64, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),            # 8x8

            # Conv3: 96 -> 128, 3x3 -> 8x8
            Conv(96, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            # Conv4: 128 -> 128, 3x3 -> 8x8
            Conv(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            # Conv5: 128 -> 128, 3x3 -> 8x8
            Conv(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),            # 4x4
        )

        # Fixed 4x4 head (no upsample)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))     # stays 4x4 on 32x32 path

        # Determine flattened feature size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            h = self.adaptive_pool(self.features(dummy))
            feat_flat = h.view(1, -1).size(1)                 # 128*4*4 = 2048 (for 32x32)

        # --- Classifier (smaller FC head) ---
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout1),
            nn.Linear(feat_flat, 256),
            nn.ReLU(inplace=True),

            nn.Dropout(p=dropout2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),

            nn.Linear(128, num_classes),
        )

        # Meta
        self.size = input_size
        self.channels = in_channels
        self.out_dim = num_classes
        self.latent_dim = 128  # penultimate layer size

    def produce_feature(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        # features before final classifier layer
        x = self.classifier[:-1](x)
        return x

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class LargeCNN(nn.Module):
    """
    LargeCNN: a larger SimpleCNN2 for 32x32 inputs
      - 4 conv layers with increasing channels
      - MaxPool after conv1, conv2, conv4  -> 32→16→8→8→4
      - BN after every conv and after FC1
      - Two FC layers (moderate size)
    """
    def __init__(
        self,
        in_channels: int = 3,
        input_size: int = 32,
        base_k: int = 128,          # base channel width (try 96/128/160)
        out_dim: int = 10,
        dropout: float = 0.20
    ):
        super().__init__()

        k1, k2, k3, k4 = base_k, base_k*2, base_k*3, base_k*4

        # --- Convolutional trunk ---
        self.conv1 = nn.Conv2d(in_channels, k1, kernel_size=5, stride=1, padding=2)  # 32x32 -> 32x32
        self.bn1   = nn.BatchNorm2d(k1)

        self.conv2 = nn.Conv2d(k1, k2, kernel_size=3, stride=1, padding=1)           # 16x16 -> 16x16
        self.bn2   = nn.BatchNorm2d(k2)

        self.conv3 = nn.Conv2d(k2, k3, kernel_size=3, stride=1, padding=1)           # 8x8   -> 8x8
        self.bn3   = nn.BatchNorm2d(k3)

        self.conv4 = nn.Conv2d(k3, k4, kernel_size=3, stride=1, padding=1)           # 8x8   -> 8x8
        self.bn4   = nn.BatchNorm2d(k4)

        self.pool = nn.MaxPool2d(2, 2)  # use after conv1, conv2, conv4

        # --- Determine flattened size dynamically ---
        with torch.no_grad():
            x = torch.zeros(1, in_channels, input_size, input_size)
            x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 32->16
            x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 16->8
            x = F.relu(self.bn3(self.conv3(x)))              # 8->8
            x = self.pool(F.relu(self.bn4(self.conv4(x))))   # 8->4
            flat = x.view(1, -1).size(1)                     # k4*4*4

        # --- Classifier (two FCs, moderate size) ---
        self.fc1 = nn.Linear(flat, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.classifier = nn.Linear(256, out_dim)
        self.dropout = nn.Dropout(p=dropout)

        # meta
        self.size = input_size
        self.channels = in_channels
        self.base_k = base_k
        self.out_dim = out_dim
        self.latent_dim = 256  # penultimate layer size

    def produce_feature(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32->16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16->8
        x = F.relu(self.bn3(self.conv3(x)))             # 8->8
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # 8->4
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.bn_fc1(self.fc1(x))))
        x = F.relu(self.fc2(x))
        return x

    def forward(self, x):
        x = self.produce_feature(x)
        x = self.classifier(x)
        return x


_VGG_CFG = {
    "D": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
}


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


class VGG16BN(nn.Module):
    """VGG16 with batch norm, adapted for 32x32 inputs."""
    def __init__(self, in_channels=3, input_size=32, out_dim=10):
        super().__init__()
        self.features = _vgg_make_layers(_VGG_CFG["D"], in_channels=in_channels, batch_norm=True)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            feat = self.features(dummy)
            feat_flat = feat.view(1, -1).size(1)
        self.fc1 = nn.Linear(feat_flat, 512)
        self.fc2 = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, out_dim)
        self.dropout = nn.Dropout()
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
    def __init__(self, in_channels=3, input_size=32, out_dim=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.classifier = nn.Linear(512, out_dim)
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
        return self.classifier(out)


__all__ = [
    "LeNet5",
    "SimpleCNN",
    "SimpleCNN2",
    "SimpleCNN3",
    "SimpleCNN4",
    "SimpleCNN5",
    "AlexNetStyleCNN",
    "LargeCNN",
    "VGG16BN",
    "ResNet18Custom",
]
