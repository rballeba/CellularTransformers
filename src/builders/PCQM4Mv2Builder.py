from builders.BaseBuilder import BaseBuilder
from datasets.BaseDataset import DataModality
from datasets.molecules.PCQM4Mv2 import PCQM4Mv2
from positional_encodings.PositionalEncodings import PositionalEncodingsType


class PCQM4Mv2Builder(BaseBuilder):
    def __init__(self, **kwargs):
        super().__init__()
        # Preprocess the kwargs to convert them into proper parameters.
        self.init_params = dict()
        for key, value in kwargs.items():
            match key:
                case "dataset_modality":
                    self.init_params["dataset_modality"] = DataModality(value)
                case "positional_encoding_type":
                    self.init_params["positional_encoding_type"] = (
                        PositionalEncodingsType(value)
                    )
                case _:
                    self.init_params[key] = value

    def build(self) -> PCQM4Mv2:
        return PCQM4Mv2(**self.init_params)
