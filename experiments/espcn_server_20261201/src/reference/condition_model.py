"""Side-path replacement for the ESPCN B3 scalar-probability conditioner."""
import torch
from torch import nn

from baseline_common import load_espcn_type
from vendor.condition import ConditionBlock


VARIANTS = ("base", "b3", "shared", "split")
BRANCH_NAMES = ("blur", "jpeg")


class ConditionESPCN(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.backbone = load_espcn_type()(2)
        if variant == "b3":
            self.b3 = ConditionBlock()
        if variant == "shared":
            self.shared_encoder = nn.Conv2d(64, 16, 3, padding=1)
            self.aux_shared = nn.Conv2d(16, 2, 1)
        if variant == "split":
            self.branches = nn.ModuleList(nn.Conv2d(64, 8, 3, padding=1) for _ in BRANCH_NAMES)
            self.aux_split = nn.ModuleList(nn.Conv2d(8, 1, 1) for _ in BRANCH_NAMES)
        if variant in ("shared", "split"):
            self.fuse_affine = nn.Conv2d(16, 64, 1)
            nn.init.zeros_(self.fuse_affine.weight)
            nn.init.zeros_(self.fuse_affine.bias)

    def forward(self, low, disabled=None):
        if disabled is not None and (self.variant != "split" or disabled not in BRANCH_NAMES):
            raise ValueError(f"Invalid branch ablation {disabled!r} for {self.variant}")
        net = self.backbone
        features2 = net.relu(net.conv2(net.relu(net.conv1(low))))
        features3 = net.relu(net.conv3(features2))
        auxiliary = {}
        if self.variant == "b3":
            result = self.b3(features2, features3, "predicted")
            features3 = result.modulated
            auxiliary["logits"] = result.logits
        elif self.variant in ("shared", "split"):
            if self.variant == "shared":
                condition = torch.nn.functional.leaky_relu(self.shared_encoder(features2), 0.1)
                auxiliary["corrections"] = self.aux_shared(condition)
            else:
                parts = [torch.nn.functional.leaky_relu(branch(features2), 0.1) for branch in self.branches]
                parts = [torch.zeros_like(part) if name == disabled else part
                         for name, part in zip(BRANCH_NAMES, parts)]
                condition = torch.cat(parts, dim=1)
                auxiliary["corrections"] = torch.cat([head(part) for head, part in zip(self.aux_split, parts)], dim=1)
            gamma, beta = self.fuse_affine(condition).chunk(2, dim=1)
            features3 = (1 + gamma) * features3 + beta
        return net.pixel_shuffle(net.conv4(features3)), auxiliary

    def inference_parameters(self):
        return sum(p.numel() for name, p in self.named_parameters() if not name.startswith("aux_"))


def correction_targets(low, without_jpeg):
    """The two signed targets telescope from observed LR to clean downsampled LR."""
    clean = low[::4].repeat_interleave(4, dim=0)
    return torch.cat((clean - without_jpeg, without_jpeg - low), dim=1)
