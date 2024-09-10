from torch import Tensor
from torchvision.ops import sigmoid_focal_loss


def binary_focal_loss(input: Tensor, target: Tensor, gamma: float = 2.0,
                      alpha: float = -1) -> Tensor:
    return sigmoid_focal_loss(input, target, alpha=alpha, gamma=gamma, reduction='mean')
