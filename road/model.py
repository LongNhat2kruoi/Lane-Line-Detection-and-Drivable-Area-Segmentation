import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class RoadNet(nn.Module):
    """Small U-Net with independent binary outputs for road and lane."""
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([block(3, 16), block(16, 32), block(32, 64)])
        self.bridge = block(64, 128)
        self.decoders = nn.ModuleList([block(192, 64), block(96, 32), block(48, 16)])
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bridge(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)


def inputs(bgr):
    return bgr.permute(0, 3, 1, 2).float() / 127.5 - 1


def loss(logits, target):
    logits = logits.float()
    weight = logits.new_tensor([2, 8]).view(2, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
    p = logits.sigmoid()
    dims = (0, 2, 3)
    dice = (2 * (p * target).sum(dims) + 1) / ((p + target).sum(dims) + 1)
    return bce + 1 - dice.mean()


def scores(counts):
    tp, predicted, actual = counts.double()
    return torch.stack([tp / (predicted + actual - tp).clamp_min(1),
                        2 * tp / (predicted + actual).clamp_min(1)], dim=1)
