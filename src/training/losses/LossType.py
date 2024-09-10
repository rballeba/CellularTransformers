from enum import Enum


class LossType(Enum):
    CROSS_ENTROPY = "cross_entropy"
    MEAN_SQUARED_ERROR = "mean_squared_error"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"
    MOLHIV_WEIGHTED_BINARY_CROSS_ENTROPY = "molhiv_weighted_binary_cross_entropy"
    BINARY_FOCAL_LOSS = "binary_focal_loss"