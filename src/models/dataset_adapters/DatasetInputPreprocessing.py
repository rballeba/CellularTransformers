from enum import Enum

from torch import nn

from models.dataset_adapters.MoleculesInputPreprocessing import MolhivInputPreprocessing


class DatasetInputPreprocessingType(Enum):
    MOLHIV_INPUT_PREPROCESSING = "molhiv_input_preprocessing"


def get_dataset_input_preprocessing_layer(input_preprocessing_type: DatasetInputPreprocessingType) -> nn.Module:
    match input_preprocessing_type:
        case DatasetInputPreprocessingType.MOLHIV_INPUT_PREPROCESSING:
            return MolhivInputPreprocessing()
        case _:
            raise ValueError(
                f"Dataset input preprocessing layer type {input_preprocessing_type} not recognized."
            )
