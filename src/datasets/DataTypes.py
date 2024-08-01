from dataclasses import dataclass
from enum import Enum
from typing import Any

import scipy
import torch
from jaxtyping import Float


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
    signals: dict[int, torch.Tensor]
    neighborhood_matrices: None | dict[NeighborhoodMatrixType, scipy.sparse.spmatrix] = None
    other_features: None | dict[Any, Float[torch.Tensor, '...']] = None
    _dim = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = max(self.signals.keys()) + 1
        return self._dim


@dataclass
class SimplicialComplexData:
    pass
