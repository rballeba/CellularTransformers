from torch import Tensor
import torch.nn.functional as F

from datasets.cv.Fusion360Segmentation import Fusion360Segmentation


def weighted_cross_entropy_fusion360(input: Tensor, target: Tensor) -> Tensor:
    class_weights_device = Fusion360Segmentation.class_weights.to(input.device)
    return F.cross_entropy(input, target, weight=Fusion360Segmentation.class_weights_device)
