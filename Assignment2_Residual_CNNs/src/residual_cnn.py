"""
Residual CNN with a reusable ResidualBlock.

    y = ReLU( F(x) + shortcut(x) ),   F(x) = BN(conv(ReLU(BN(conv(x)))))

* identity shortcut   : shortcut(x) = x                      (input/output shapes equal)
* projection shortcut : shortcut(x) = BN(conv1x1_stride(x))  (channels and/or resolution change)
"""
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        # A 1x1 projection is needed whenever F(x) and x would have different shapes.
        self.uses_projection = (stride != 1) or (in_ch != out_ch)
        if self.uses_projection:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(out_ch))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))          # first conv-BN-ReLU
        out = self.bn2(self.conv2(out))                    # F(x): second conv-BN (no ReLU yet)
        skip = self.shortcut(x)                            # x, or its projection
        if out.shape != skip.shape:                        # dimensions must match before addition
            raise RuntimeError(f"Residual shape mismatch: F(x) {tuple(out.shape)} vs "
                               f"shortcut {tuple(skip.shape)}")
        return self.relu(out + skip)                       # y = ReLU(F(x) + x)


class ResidualCNN(nn.Module):
    def __init__(self, num_classes=10, widths=(16, 32, 64), blocks_per_stage=2, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU())
        blocks, in_ch = [], widths[0]
        for stage, width in enumerate(widths):
            for b in range(blocks_per_stage):
                stride = 2 if (stage > 0 and b == 0) else 1
                blocks.append(ResidualBlock(in_ch, width, stride))
                in_ch = width
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(in_ch, 128), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.stages(self.stem(x))))
