from enum import Enum


class LossType(Enum):
    CROSS_ENTROPY = "cross_entropy"
    MEAN_SQUARED_ERROR = "mean_squared_error"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"
    MOLHIV_WEIGHTED_BINARY_CROSS_ENTROPY = "molhiv_weighted_binary_cross_entropy"
    BINARY_FOCAL_LOSS = "binary_focal_loss"
    BINARY_FOCAL_LOSS_SMALL_IMPACT = "binary_focal_loss_small_impact"
    FUSION_360_WEIGHTED_CROSS_ENTROPY = "fusion_360_weighted_cross_entropy"
