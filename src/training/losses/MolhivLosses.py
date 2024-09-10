import torch
from torch import Tensor
import torch.nn.functional as F

from datasets.molecules.Molhiv import Molhiv

_pos_weight_molhiv = Molhiv.negative_samples / Molhiv.positive_samples


def binary_cross_entropy_with_logits_molhiv(input: Tensor, target: Tensor) -> Tensor:
    return F.binary_cross_entropy_with_logits(input, target,
                                              pos_weight=torch.tensor([_pos_weight_molhiv],
                                                                      device=input.device))


