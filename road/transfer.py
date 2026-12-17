import torch
from torch import nn
import torch.nn.functional as F

from .model import RoadNet, block


class ResUNet(nn.Module):
    """ResNet34 encoder and a skip decoder with logits at half resolution."""
    size = (640, 360)

    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import resnet34, ResNet34_Weights
        net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.encoder = nn.ModuleList([
            nn.Sequential(net.conv1, net.bn1, net.relu),
            nn.Sequential(net.maxpool, net.layer1),
            net.layer2, net.layer3, net.layer4])
        self.decoder = nn.ModuleList([block(512+256, 128), block(128+128, 64),
                                      block(64+64, 48), block(48+64, 24)])
        self.head = nn.Conv2d(24, 2, 1)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, x):
        size = x.shape[-2:]
        x = ((x.flip(1) + 1) * .5 - self.mean) / self.std
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], 1))
        return F.interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)


def restore(path, device):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net = ResUNet() if "encoder.0.0.weight" in weights else RoadNet()
    net.load_state_dict(weights)
    return net.to(device, memory_format=torch.channels_last).eval()


def augment(rows):
    """Apply joint flip and photometric changes to BGR pixels on GPU."""
    n, h, w, _ = rows.shape
    def rand():
        return torch.rand(n, 1, 1, 1, device=rows.device)
    rows = torch.where(rand() < .5, rows.flip(2), rows)
    packed = rows[..., 3]
    target = torch.stack([packed & 1, packed >> 1], dim=1).float()
    x = rows[..., :3].permute(0, 3, 1, 2).float()/255
    # Reduce marking contrast towards a local background estimate.
    smooth = F.interpolate(F.avg_pool2d(x, 8), size=(h, w), mode="bilinear", align_corners=False)
    x = torch.lerp(x, smooth, (rand() < .2)*(.35+.4*rand())*target[:, 1:2])
    # Darken an oblique strip and simulate lower exposure.
    u = torch.linspace(0, 1, w, device=x.device)[None, None, None, :]
    v = torch.linspace(0, 1, h, device=x.device)[None, None, :, None]
    strip = (u - rand() + (v-.5)*(rand()*2-1)).abs()
    shadow = (1-(strip-.08-.18*rand()).clamp(0, .04)/.04)
    x *= 1-shadow*(rand() < .25)*(.25+.3*rand())
    night = rand() < .18
    x *= torch.where(night, .25+.35*rand(), .85+.3*rand())
    # Sparse slanted streaks at half resolution.
    drops = (torch.rand(n, 1, h//2, w//2, device=x.device) < .003).float()
    streaks = sum(drops.roll((i, i//3), (2, 3)) for i in range(8))
    rain = F.interpolate(streaks, size=(h,w), mode="bilinear", align_corners=False)
    x += (rand() < .2)*(.045+.22*rain)
    return x.clamp_(0, 1)*2-1, target
