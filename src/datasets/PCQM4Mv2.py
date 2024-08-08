import os
from typing import Optional

import torch
from jaxtyping import Int
from torch_geometric.data import Data

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.positional_encodings.PositionalEncodings import PositionalEncodingsType


class PCQM4Mv2(BaseDataset):
    """PCQM4Mv2 is a large-scale molecule dataset from OGB. Objective: predicting DFT-calculated HOMO-LUMO energy gap
    of molecules."""

    def __init__(self, dataset_modality: DataModality,
                 dim_positional_encodings: int = 8,
                 save_dir_root: str = "./data",
                 positional_encoding_type: PositionalEncodingsType =
                 PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 ):
        super().__init__(task_modality=TaskModality.WHOLE_INPUT_REGRESSION,
                         dataset_modality=dataset_modality)
        self.save_dir_root = save_dir_root

    @property
    def raw_save_dir(self):
        return os.path.join(self.save_dir_root, 'pcqm4mv2_raw')

    @property
    def processed_save_dir(self):
        pass # TODO: Por aquí


    def to_data(self, index) -> Data:
        pass

    def to_cell_complex(self, index) -> CellComplexData:
        pass

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        pass

    @property
    def label_length(self) -> int:
        1

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        pass

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        pass

    @property
    def valid_indices(self) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        pass
