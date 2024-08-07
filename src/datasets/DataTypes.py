from dataclasses import dataclass
from enum import Enum
from typing import Any

import scipy
import torch
from dgl.sparse import SparseMatrix
from jaxtyping import Float

from utils import scipy_sparse_matrix_to_dgl_sparse


class NeighborhoodType(Enum):
    ADJACENCY = 0
    COADJACENCY = 1
    BOUNDARY = 2


@dataclass
class NeighborhoodMatrixType:
    type: NeighborhoodType
    dimension: int


@dataclass
class CellComplexData:
    signals: dict[int, Float[torch.Tensor, "..."]]
    neighborhood_matrices: None | dict[NeighborhoodMatrixType, scipy.sparse.spmatrix | SparseMatrix] = None
    other_features: None | dict[Any, Float[torch.Tensor, '...']] = None
    batch_size: int = 1
    _dim = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = max(self.signals.keys()) + 1
        return self._dim

    def to(self, device: torch.device) -> "CellComplexData":
        """
        Moves the data to the specified device. If neighborhood matrices are present and have a scipy.sparse.spmatrix
        format, they are converted to dgl.SparseMatrix format in the correct device.
        :param device: The device to move the data to.
        :return: The data in the specified device.
        """
        # First, we move the signals to the device.
        signals = {key: value.to(device) for key, value in self.signals.items()}
        if self.neighborhood_matrices is not None:
            neighborhood_matrices = {
                key: value.to(device) if isinstance(value, SparseMatrix)
                else scipy_sparse_matrix_to_dgl_sparse(value).to(device)
                for key, value in self.neighborhood_matrices.items()
            }
        else:
            neighborhood_matrices = None
        other_features = {key: value.to(device) for key, value in self.other_features.items()} \
            if self.other_features else None
        return CellComplexData(signals=signals, neighborhood_matrices=neighborhood_matrices,
                               other_features=other_features, batch_size=self.batch_size)


@dataclass
class SimplicialComplexData:
    pass
