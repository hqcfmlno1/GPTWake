# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All rights reserved.
# Adapted from the BC-ResNet reference. See assets/BC-ResNet-LICENSE.txt.

"""BC-ResNet architecture used by the distilled wake-word checkpoint."""

from torch import nn


class SubSpectralNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.ssnorm = nn.BatchNorm2d(channels * 5)

    def forward(self, x):
        b, c, f, t = x.shape
        return self.ssnorm(x.reshape(b, c * 5, f // 5, t)).reshape(b, c, f, t)


class ConvBlock(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BCResBlock(nn.Module):
    def __init__(self, input_channels: int, channels: int, dilation: int, frequency_stride: int):
        super().__init__()
        self.transition = input_channels != channels
        layers = []
        if self.transition:
            layers.append(
                ConvBlock(
                    nn.Conv2d(input_channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(),
                )
            )
        layers.append(
            ConvBlock(
                nn.Conv2d(
                    channels,
                    channels,
                    (3, 1),
                    stride=(frequency_stride, 1),
                    padding=(1, 0),
                    groups=channels,
                    bias=False,
                ),
                SubSpectralNorm(channels),
            )
        )
        self.f2 = nn.Sequential(*layers)
        self.f1 = nn.Sequential(
            ConvBlock(
                nn.Conv2d(
                    channels,
                    channels,
                    (1, 3),
                    padding=(0, dilation),
                    dilation=(1, dilation),
                    groups=channels,
                    bias=False,
                ),
                nn.BatchNorm2d(channels),
                nn.SiLU(),
            ),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        frequency = self.f2(x)
        temporal = self.f1(frequency.mean(dim=2, keepdim=True))
        result = frequency + temporal
        if not self.transition:
            result = result + x
        return result.relu()


class BCResNet(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.cnn_head = nn.Sequential(
            nn.Conv2d(1, 2 * width, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(2 * width),
            nn.ReLU(),
        )
        stages = []
        in_channels = 2 * width
        for i, (channels, blocks, stride) in enumerate(
            zip(
                (width, 3 * width // 2, 2 * width, 5 * width // 2),
                (2, 2, 4, 4),
                (1, 2, 2, 1),
                strict=True,
            )
        ):
            stages.append(
                nn.Sequential(
                    BCResBlock(in_channels, channels, 2**i, stride),
                    *(BCResBlock(channels, channels, 2**i, 1) for _ in range(1, blocks)),
                )
            )
            in_channels = channels
        # Keep the reference names so existing checkpoints load strictly.
        self.BCBlocks = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 5, padding=(0, 2), groups=in_channels, bias=False),
            nn.Conv2d(in_channels, 4 * width, 1, bias=False),
            nn.BatchNorm2d(4 * width),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(4 * width, 1, 1),
        )

    def forward(self, mel):
        return self.classifier(self.BCBlocks(self.cnn_head(mel.unsqueeze(1)))).flatten(1)
