from typing import Any

import numpy as np
import scipy
import torch
from dgl import sparse as dglsp


def scipy_sparse_matrix_to_dgl_sparse(scipy_sparse_matrix: scipy.sparse.spmatrix) -> dglsp.SparseMatrix:
    scipy_sparse_matrix = scipy_sparse_matrix.tocoo()
    rows = scipy_sparse_matrix.row
    cols = scipy_sparse_matrix.col
    values = scipy_sparse_matrix.data
    indices = torch.LongTensor(np.vstack([rows, cols]))
    values = torch.FloatTensor(values)
    size = scipy_sparse_matrix.shape
    return dglsp.spmatrix(indices, values, size)


def dict_of_tensors_to_device(tensor_dict: dict[Any, torch.Tensor], device: torch.device) -> dict[Any, torch.Tensor]:
    return {key: value.to(device) for key, value in tensor_dict.items()}


def list_of_tensors_to_device(tensor_list: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    return [x.to(device) for x in tensor_list]
