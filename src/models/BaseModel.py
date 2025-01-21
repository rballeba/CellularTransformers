from abc import ABC, abstractmethod
from typing import final

import torch
from jaxtyping import Float
from torch import nn
from torch_geometric.data import Data

from datasets.BaseDataset import DataModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData


class BaseModel(nn.Module, ABC):
    """Base class for models. It allows to implement models that can be used in different data modalities, including
    graphs, cell complexes, and simplicial complexes. The modality of the model instance is defined by the
    dataset_modality parameter, of type DataModality.

    The models inheriting from BaseModel should implement the following methods depending on the modalities they
    can be used in:

    - forward_cell_complex: forward pass for cell complexes.
    - forward_simplicial_complex: forward pass for simplicial complexes.
    - forward_graph: forward pass for graphs.

    Usually, models are implemented only for one modality, so only one of the above methods is implemented, and
    the other two raise a NotImplementedError. The forward method is implemented to call the correct forward method
    based on the dataset modality. The forward method should not be overwritten by the inheriting classes.
    """

    def __init__(self, dataset_modality: DataModality):
        super().__init__()
        self.dataset_modality = dataset_modality

    @abstractmethod
    def forward_cell_complex(self, x: CellComplexData) -> Float[torch.Tensor, "..."]:
        """
        Forward pass for cell complexes.
        :param x: CellComplexData instance containing the input data, either as a batch or a single sample.
        :return: The output of the model.
        """
        pass

    @abstractmethod
    def forward_simplicial_complex(
            self, x: SimplicialComplexData
    ) -> Float[torch.Tensor, "..."]:
        """
        Forward pass for simplicial complexes.
        :param x: SimplicialComplexData instance containing the input data, either as a batch or a single sample.
        :return: The output of the model.
        """
        pass

    @abstractmethod
    def forward_graph(self, x: Data) -> Float[torch.Tensor, "..."]:
        """
        Forward pass for graphs.
        :param x: Data instance containing the input data, either as a batch or a single sample.
        :return: The output of the model.
        """
        pass

    @final
    def forward(
            self, x: CellComplexData | SimplicialComplexData | Data
    ) -> Float[torch.Tensor, "..."]:
        match self.dataset_modality:
            case DataModality.CELL_COMPLEX:
                return self.forward_cell_complex(x)
            case DataModality.SIMPLICIAL_COMPLEX:
                return self.forward_simplicial_complex(x)
            case DataModality.GRAPH:
                return self.forward_graph(x)
            case _:
                raise ValueError(f"Unknown dataset modality {self.dataset_modality}")

    @property
    @abstractmethod
    def label_length(self) -> int:
        """
        Length of the labels.
        :return: Length of the labels.
        """
        pass

    @abstractmethod
    def get_neighborhood_matrices_used(self) -> list[torch.Tensor]:
        """
        Returns the neighborhood matrices used in the model. None if the model does not use neighborhood matrices.
        :return: List of neighborhood matrices.
        """
        pass
