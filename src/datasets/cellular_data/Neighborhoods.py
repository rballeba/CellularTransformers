import scipy
from toponetx import CellComplex

from CellComplexCombinatorics import (
    cc_incidence_matrix,
    lower_adjacency,
    upper_adjacency,
    down_laplacian_matrix,
    up_laplacian_matrix,
    hodge_laplacian_matrix,
)
from datasets.DataTypes import NeighborhoodMatrixType, NeighborhoodType
from datasets.cellular_data.CellularDistance import cellular_distance


def get_boundary_matrix(cell_complex: CellComplex, dim: int) -> scipy.sparse.spmatrix:
    return cc_incidence_matrix(cell_complex=cell_complex, rank=dim)


def get_lower_adjacency_matrix(
        cell_complex: CellComplex, dim: int
) -> scipy.sparse.spmatrix:
    return lower_adjacency(cell_complex=cell_complex, dim=dim)


def get_upper_adjacency_matrix(
        cell_complex: CellComplex, dim: int
) -> scipy.sparse.spmatrix:
    return upper_adjacency(cell_complex=cell_complex, dim=dim)


def get_lower_hodge_laplacian_matrix(
        cell_complex: CellComplex, dim: int
) -> scipy.sparse.spmatrix:
    return down_laplacian_matrix(cell_complex=cell_complex, rank=dim)


def get_upper_hodge_laplacian_matrix(
        cell_complex: CellComplex, dim: int
) -> scipy.sparse.spmatrix:
    return up_laplacian_matrix(cell_complex=cell_complex, rank=dim)


def get_laplacian_matrix(cell_complex: CellComplex, dim: int) -> scipy.sparse.spmatrix:
    return hodge_laplacian_matrix(cell_complex=cell_complex, rank=dim)


def get_all_neighborhood_matrices(
        cell_complex: CellComplex,
) -> dict[NeighborhoodMatrixType, scipy.sparse.spmatrix]:
    neighborhood_matrices = dict()
    barycentric_distance_matrices = cellular_distance(cell_complex)
    # we iterate over all possible neighborhood types
    for neigh_type in NeighborhoodType:
        for dim in range(cell_complex.dim + 1):
            # Get the neighborhood type based on matrix type and dimension.
            n_type = NeighborhoodMatrixType(type=neigh_type, dimension=dim)
            match neigh_type:
                case NeighborhoodType.UPPER_ADJACENCY:
                    if dim < cell_complex.dim:
                        neighborhood_matrices[n_type] = get_upper_adjacency_matrix(
                            cell_complex=cell_complex, dim=dim
                        )
                case NeighborhoodType.LOWER_ADJACENCY:
                    if dim > 0:
                        neighborhood_matrices[n_type] = get_lower_adjacency_matrix(
                            cell_complex=cell_complex, dim=dim
                        )
                case NeighborhoodType.BOUNDARY:
                    if dim > 0:
                        neighborhood_matrices[n_type] = get_boundary_matrix(
                            cell_complex=cell_complex, dim=dim
                        )
                case NeighborhoodType.UPPER_HODGE_LAPLACIAN:
                    if dim < cell_complex.dim:
                        neighborhood_matrices[n_type] = (
                            get_upper_hodge_laplacian_matrix(
                                cell_complex=cell_complex, dim=dim
                            )
                        )
                case NeighborhoodType.LOWER_HODGE_LAPLACIAN:
                    if dim > 0:
                        neighborhood_matrices[n_type] = (
                            get_lower_hodge_laplacian_matrix(
                                cell_complex=cell_complex, dim=dim
                            )
                        )
                case NeighborhoodType.HODGE_LAPLACIAN:
                    neighborhood_matrices[n_type] = get_laplacian_matrix(
                        cell_complex=cell_complex, dim=dim
                    )
                case NeighborhoodType.BARYCENTRIC_DISTANCE:
                    neighborhood_matrices[n_type] = barycentric_distance_matrices[dim]

    # After we generate all the neighborhood matrices, we return them.
    return neighborhood_matrices
