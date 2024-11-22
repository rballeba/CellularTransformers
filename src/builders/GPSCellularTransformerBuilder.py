from builders.BaseBuilder import BaseBuilder
from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.GPSCellularTransformer import GPSCellularTransformer
from models.cellular.transformer.InputPreprocessing import InputPreprocessing
from models.cellular.transformer.Readout import Readout
from models.cellular.transformer.TensorDiagram import TensorDiagram
from models.cellular.transformer.layers.attention.MaskType import MaskType
from positional_encodings.PositionalEncodings import PositionalEncodingsType


class GPSCellularTransformerBuilder(BaseBuilder):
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
                case "layer_tensor_diagrams":
                    if isinstance(value, list):
                        proc_layer_tensor_diagrams = list()
                        for v in value:
                            proc_layer_tensor_diagrams.append(TensorDiagram(v))
                    elif value is None or value == "None":
                        proc_layer_tensor_diagrams = None
                    else:
                        proc_layer_tensor_diagrams = TensorDiagram(value)
                    self.init_params["layer_tensor_diagrams"] = (
                        proc_layer_tensor_diagrams
                    )
                case "positional_encoding_type":
                    self.init_params["positional_encoding_type"] = (
                        PositionalEncodingsType(value)
                    )
                case "readout":
                    self.init_params["readout"] = Readout(value)
                case "attention_mask_types":
                    if isinstance(value, list):
                        proc_attention_mask_types = list()
                        for v in value:
                            proc_attention_mask_types.append(MaskType(v))
                    else:
                        proc_attention_mask_types = MaskType(value)
                    self.init_params["attention_mask_types"] = proc_attention_mask_types
                case _:
                    self.init_params[key] = value

            setattr(self, key, value)

    def build(self) -> GPSCellularTransformer:
        return GPSCellularTransformer(**self.init_params)
