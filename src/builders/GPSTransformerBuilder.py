from builders.BaseBuilder import BaseBuilder
from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.GPSCellularTransformer import GPSCellularTransformer
from models.cellular.transformer.InputPreprocessing import InputPreprocessing
from models.cellular.transformer.Readout import Readout
from models.cellular.transformer.TensorDiagram import TensorDiagram
from models.cellular.transformer.layers.attention.MaskType import MaskType
from positional_encodings.PositionalEncodings import PositionalEncodingsType


class GPSTransformerBuilder(BaseBuilder):
    def __init__(self, **kwargs):
        super().__init__()
        # Preprocess the kwargs to convert them into proper parameters.
        self.init_params = dict()
        for key, value in kwargs.items():
            match key:
                case "initialization":
                    self.init_params["initialization"] = WeightInitialization(value)
                case "input_preprocessing_type":
                    if isinstance(value, dict):
                        proc_preprocessing_type = dict()
                        for k, v in value.items():
                            proc_preprocessing_type[k] = InputPreprocessing[v]
                    else:
                        proc_preprocessing_type = InputPreprocessing(value)
                    self.init_params["input_preprocessing_type"] = (
                        proc_preprocessing_type
                    )
                case "positional_encoding_type":
                    self.init_params["positional_encoding_type"] = (
                        PositionalEncodingsType(value)
                    )
                case _:
                    self.init_params[key] = value

            setattr(self, key, value)

    def build(self) -> GPSCellularTransformer:
        return GPSCellularTransformer(**self.init_params)
