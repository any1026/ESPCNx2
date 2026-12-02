"""Parameter-matched joint and sequential ESPCN correction modules."""
import torch
from torch import nn

from baseline_common import load_espcn_type


VARIANTS = ("base", "joint", "parallel", "split", "split_aux")


def conditioned_features(features, condition):
    maps = condition[:, :, None, None].expand(-1, -1, features.shape[-2], features.shape[-1])
    return torch.cat((features, maps), dim=1)


class ResidualCorrection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(34, width, 3, padding=1)
        self.out = nn.Conv2d(width, 32, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, features, condition):
        return self.out(self.conv(conditioned_features(features, condition)).relu())


class ParallelCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.jpeg = nn.Conv2d(34, 8, 3, padding=1)
        self.blur = nn.Conv2d(34, 8, 3, padding=1)
        self.fuse = nn.Conv2d(16, 32, 1, bias=False)
        nn.init.zeros_(self.fuse.weight)

    def forward(self, features, condition):
        common = conditioned_features(features, condition)
        jpeg = self.jpeg(common).relu() * condition[:, 1, None, None, None]
        blur = self.blur(common).relu() * condition[:, 0, None, None, None]
        return self.fuse(torch.cat((jpeg, blur), dim=1))


class SplitESPCN(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.backbone = load_espcn_type()(2)
        if variant == "joint":
            self.joint = ResidualCorrection(16)
        elif variant == "parallel":
            self.parallel = ParallelCorrection()
        elif variant in ("split", "split_aux"):
            self.jpeg = ResidualCorrection(8)
            self.blur = ResidualCorrection(8)
        if variant == "split_aux":
            self.jpeg_readout = nn.Conv2d(32, 1, 1, bias=False)

    def forward(self, low, condition, disabled=None):
        net = self.backbone
        features = net.relu(net.conv1(low))
        features = net.relu(net.conv2(features))
        features = net.relu(net.conv3(features))
        intermediate = None
        if self.variant == "joint":
            active = condition.amax(dim=1)[:, None, None, None]
            features = features + active * self.joint(features, condition)
        elif self.variant == "parallel":
            features = features + self.parallel(features, condition)
        elif self.variant in ("split", "split_aux"):
            jpeg_gate = condition[:, 1, None, None, None]
            blur_gate = condition[:, 0, None, None, None]
            if disabled != "jpeg":
                jpeg_residual = jpeg_gate * self.jpeg(features, condition)
                features = features + jpeg_residual
                if self.variant == "split_aux":
                    intermediate = low + self.jpeg_readout(jpeg_residual)
            if disabled != "blur":
                features = features + blur_gate * self.blur(features, condition)
        return net.pixel_shuffle(net.conv4(features)), intermediate

    def inference_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith("jpeg_readout."))
