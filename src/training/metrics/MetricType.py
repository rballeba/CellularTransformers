from enum import Enum


class MetricType(Enum):
    MULTICLASS_ACCURACY = "accuracy"
    BINARY_ACCURACY = "binary_accuracy"
    MEAN_ABSOLUTE_ERROR = "mean_absolute_error"
    OGB_MOLHIV_AUCROC = "ogb_molhiv_aucroc"
    SEGMENTATION = "segmentation"
