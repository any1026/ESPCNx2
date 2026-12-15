"""Paired constant and predicted degradation conditioning for ESPCN x2."""

from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn


ConditionMode = Literal['constant', 'predicted']
LABEL_ORDER = ('blur', 'jpeg')


class ConditionOutput(NamedTuple):
    modulated: Tensor
    logits: Tensor
    probabilities: Tensor
    condition: Tensor


class ConditionBlock(nn.Module):
    """Predict from post-ReLU conv2 and modulate post-ReLU conv3."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 2))
        self.affine = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 64))
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self, feature2: Tensor, feature3: Tensor, mode: ConditionMode) -> ConditionOutput:
        if (feature2.ndim != 4 or feature3.ndim != 4 or feature2.size(1) != 64
                or feature3.size(1) != 32 or feature2.shape[0] != feature3.shape[0]
                or feature2.shape[2:] != feature3.shape[2:]):
            raise ValueError('Expected matching N x 64 x H x W and N x 32 x H x W features')

        logits = self.head(feature2.mean(dim=(2, 3)))
        probabilities = logits.sigmoid()
        if mode == 'constant':
            condition = torch.full_like(probabilities, 0.5)
        elif mode == 'predicted':
            # The classification loss supervises the prediction head in both variants.
            condition = probabilities.detach()
        else:
            raise ValueError(f'Unknown condition mode: {mode!r}')

        gamma, beta = self.affine(condition).chunk(2, dim=1)
        modulated = (1 + gamma[:, :, None, None]) * feature3 + beta[:, :, None, None]
        return ConditionOutput(modulated, logits, probabilities, condition)


def forward_espcn(backbone: nn.Module, block: ConditionBlock, lr: Tensor,
                  mode: ConditionMode) -> tuple[Tensor, ConditionOutput]:
    """Use the layers of A's pinned Net and return SR plus auxiliary outputs."""
    feature1 = backbone.relu(backbone.conv1(lr))
    feature2 = backbone.relu(backbone.conv2(feature1))
    feature3 = backbone.relu(backbone.conv3(feature2))
    auxiliary = block(feature2, feature3, mode)
    sr = backbone.pixel_shuffle(backbone.conv4(auxiliary.modulated))
    return sr, auxiliary
