import numpy as np
from scipy import linalg
import torch
from jaxtyping import Float
from toponetx import CellComplex, SimplicialComplex

from CellComplexCombinatorics import compute_hodge_laplacian_matrix, normalize_laplacian
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from positional_encodings.BasePositionalEncodings import BasePositionalEncodings


def _hodge_laplacian_eigenvalues(
        t_complex: SimplicialComplex | CellComplex | CellComplexBRep,
        dim_positional_encodings: int,
        length_pos_enc: int,
        padding=False,
        normalize=False,
):
    H = compute_hodge_laplacian_matrix(t_complex, dim_positional_encodings, signed=True)
    n = H.shape[0]
    if normalize:
        H = normalize_laplacian(H)
    if not padding and n <= length_pos_enc:
        assert (
                "the number of eigenvalues k must be smaller than the number of "
                + f"nodes n, {length_pos_enc} and {n} detected."
        )
    eigenvalues = np.float32(np.real(linalg.eigvals(H.todense())))
    padding_size = length_pos_enc - n
    if padding_size > 0:
        eigenvalues = np.concatenate((eigenvalues, np.zeros(padding_size)), axis=0)
    else:
        eigenvalues = eigenvalues[:length_pos_enc]
    # Repeat for all the cells
    return np.tile(eigenvalues, (n, 1))


class HodgeLaplacianEigenvaluesPE(BasePositionalEncodings):
    def generate_positional_encodings(
            self,
            t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
            length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        pe = dict()
        for dim in range(t_complex.dim + 1):
            pes = _hodge_laplacian_eigenvalues(
                t_complex,
                dim,
                length_positional_encodings,
                padding=True,
                normalize=False,
            )
            pe[dim] = torch.tensor(pes, dtype=torch.float32)
        return pe
