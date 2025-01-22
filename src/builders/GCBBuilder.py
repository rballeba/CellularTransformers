from builders.BaseBuilder import BaseBuilder
from datasets.BaseDataset import DataModality
from datasets.others.GCB import GraphClassificationBenchDataset
from positional_encodings.PositionalEncodings import PositionalEncodingsType


class GCBBuilder(BaseBuilder):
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

    def build(self) -> GraphClassificationBenchDataset:
        return GraphClassificationBenchDataset(**self.init_params)
