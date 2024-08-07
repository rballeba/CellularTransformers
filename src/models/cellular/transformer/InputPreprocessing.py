from enum import Enum

from models.cellular.transformer.layers.NoPositionalEncoding import NoPositionalEncoding
from models.cellular.transformer.layers.SumPositionalEncoding import SumPositionalEncoding


class InputPreprocessing(Enum):
    SUM_POSITIONAL_ENCODINGS = "sum_positional_encodings"
    NO_POSITIONAL_ENCODINGS = "no_positional_encodings"
    CONCATENATION_POSITIONAL_ENCODINGS = "concatenation_positional_encodings"


def get_input_preprocessing_layer(input_preprocessing_type: InputPreprocessing):
    match input_preprocessing_type:
        case InputPreprocessing.SUM_POSITIONAL_ENCODINGS:
            return SumPositionalEncoding
        case InputPreprocessing.NO_POSITIONAL_ENCODINGS:
            return NoPositionalEncoding
        case InputPreprocessing.CONCATENATION_POSITIONAL_ENCODINGS:
            return ConcatenationPositionalEncoding
        case _:
            raise ValueError(
                f"Positional encoding layer type {input_preprocessing_type} not recognized."
            )
