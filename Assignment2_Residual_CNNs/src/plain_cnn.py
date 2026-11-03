"""
Plain CNN (NO skip connections), built from scratch.

Layout:  stem conv -> 3 stages x N blocks (each block = conv-BN-ReLU, conv-BN-ReLU)
         -> global average pooling -> FC(128) -> ReLU -> Dropout -> FC(10)
Down-sampling is done by stride-2 convolutions at the start of stages 2 and 3
(32x32 -> 16x16 -> 8x8). It is deliberately the SAME network as ResidualCNN with the
skip connections removed, so the comparison isolates the effect of the skips.
"""
import torch.nn as nn


class PlainBlock(nn.Module):
    """conv3x3-BN-ReLU -> conv3x3-BN-ReLU, no shortcut."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class PlainCNN(nn.Module):
    def __init__(self, num_classes=10, widths=(16, 32, 64), blocks_per_stage=2, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU())
        blocks, in_ch = [], widths[0]
        for stage, width in enumerate(widths):
            for b in range(blocks_per_stage):
                stride = 2 if (stage > 0 and b == 0) else 1
                blocks.append(PlainBlock(in_ch, width, stride))
                in_ch = width
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(in_ch, 128), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.stages(self.stem(x))))
