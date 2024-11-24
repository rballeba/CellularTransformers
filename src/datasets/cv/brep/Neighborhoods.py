import scipy

from datasets.DataTypes import NeighborhoodMatrixType, NeighborhoodType
from datasets.cellular_data.CellularDistance import cellular_distance
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from datasets.cv.brep.CombinatoricsBrep import get_boundary_matrix, get_lower_adjacency_matrix, \
    get_upper_adjacency_matrix, get_lower_hodge_laplacian_matrix, get_upper_hodge_laplacian_matrix, get_laplacian_matrix


def get_all_neighborhood_matrices(
        cell_complex: CellComplexBRep,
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
