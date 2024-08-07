from typing import Any

import numpy as np
import scipy
import torch
import yaml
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
