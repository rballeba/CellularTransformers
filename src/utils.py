import importlib
from typing import Callable
from functools import partial
from typing import Any
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy
import torch
from dgl import sparse as dglsp
from dgl.sparse import SparseMatrix
from tqdm import tqdm


def scipy_sparse_matrix_to_dgl_sparse(
        scipy_sparse_matrix: scipy.sparse.spmatrix,
) -> dglsp.SparseMatrix:
    scipy_sparse_matrix = scipy_sparse_matrix.tocoo()
    rows = scipy_sparse_matrix.row
    cols = scipy_sparse_matrix.col
    values = scipy_sparse_matrix.data
    indices = torch.LongTensor(np.vstack([rows, cols]))
    values = torch.FloatTensor(values)
    size = scipy_sparse_matrix.shape
    # If there are no indices or values, we set the element (0, 0) to 0.0, as DGL does not support empty matrices.
    if indices.numel() == 0 and values.numel() == 0:
        indices = torch.LongTensor([[0], [0]])
        values = torch.FloatTensor([0.0])
    return dglsp.spmatrix(indices, values, size)


def dict_of_tensors_to_device(
        tensor_dict: dict[Any, torch.Tensor], device: torch.device
) -> dict[Any, torch.Tensor]:
    return {key: value.to(device) for key, value in tensor_dict.items()}


def list_of_tensors_to_device(
        tensor_list: list[torch.Tensor], device: torch.device
) -> list[torch.Tensor]:
    return [x.to(device) for x in tensor_list]


def generate_repeated_sparse_matrix(S: SparseMatrix, times: int) -> SparseMatrix:
    """
    Allows to generate a sparse matrix with multiple repeated coefficients. Useful
    for summing a sparse matrix to another one with more than one channel.
    :param S: Sparse matrix
    :param times: Number of times to repeat the coefficients
    :return: Sparse matrix with repeated coefficients
    """
    indices = S.indices()
    values = S.val
    new_values = values.repeat_interleave(times).view(-1, times)
    return dglsp.spmatrix(indices, new_values, shape=(S.shape[0], S.shape[1]))


def import_and_retrieve_class(class_string: str) -> Any:
    module_name, class_name = class_string.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def build_class(class_string: str, *args, **kwargs) -> Any:
    class_ = import_and_retrieve_class(class_string)
    return class_(*args, **kwargs)


def partial_class_initialization(class_string: str, *args, **kwargs) -> Any:
    class_ = import_and_retrieve_class(class_string)
    return partial(class_, *args, **kwargs)


def concat_tensors(tensors: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
    if tensors[0].dim() == 0:
        return torch.stack(tensors, dim=dim)
    return torch.cat(tensors, dim=dim)


def execute_multithread_with_block(function: Callable, args: list[Any], max_workers: int = 8):
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(function, arg) for arg in args
        ]
        try:
            for _ in tqdm(as_completed(futures), total=len(futures)):
                pass  # This will update the progress bar as tasks complete
        except Exception as e:
            print(f"Exception occurred: {e}")
            print(f"Trying to shut down the executor...")
            executor.shutdown(wait=False)
            print(f"Executor shut down.")
            raise e


def dense_tensor_to_scipy_sparse(dense_tensor: torch.Tensor) -> scipy.sparse.spmatrix:
    return scipy.sparse.csr_matrix(dense_tensor.numpy())
