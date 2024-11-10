from torch import Tensor
import torch.nn.functional as F

from datasets.cv.Fusion360Segmentation import Fusion360Segmentation


def weighted_cross_entropy_fusion360(input: Tensor, target: Tensor) -> Tensor:
    return F.cross_entropy(input, target, weight=Fusion360Segmentation.class_weights)
