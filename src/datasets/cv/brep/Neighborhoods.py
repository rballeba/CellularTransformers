import scipy
from toponetx import incidence_to_adjacency

from positional_encodings.BarycentricSubdivision import cellular_distance
from datasets.DataTypes import NeighborhoodMatrixType, NeighborhoodType
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from utils import dense_tensor_to_scipy_sparse


def lower_adjacency(cell_complex: CellComplexBRep, dim: int, s: int = 1) -> scipy.sparse.spmatrix:
    # A cell is neighbor of itself and all the other cells appearing in the lower hodge laplacian.
    if dim == 0:
        return scipy.sparse.coo_matrix(
            (len(cell_complex.vertices), len(cell_complex.vertices))
        )
    else:
        B = dense_tensor_to_scipy_sparse(cell_complex.get_incidence_matrix(dim))
        A = incidence_to_adjacency(B, s=s)
        return A.tocoo()


def upper_adjacency(cell_complex: CellComplexBRep, dim: int, s: int = 1) -> scipy.sparse.spmatrix:
    if cell_complex.dim == dim:
        match dim:
            case 0:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.vertices), len(cell_complex.vertices))
                )
            case 1:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.edges), len(cell_complex.edges))
                )
            case 2:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.faces), len(cell_complex.faces))
                )
    else:
        # A cell is neighbor of itself and all the other cells appearing in the upper hodge laplacian.
        B_T = dense_tensor_to_scipy_sparse(cell_complex.get_incidence_matrix(dim + 1)).transpose()
        A = incidence_to_adjacency(B_T, s=s)
        return A.tocoo()


def get_boundary_matrix(cell_complex: CellComplexBRep, dim: int) -> scipy.sparse.spmatrix:
    if dim in [1, 2]:
        dense_b_matrix = cell_complex.get_boundary_matrix(dim)
        return dense_tensor_to_scipy_sparse(dense_b_matrix)
    else:
        raise ValueError(f"Boundary matrix not implemented for dimension {dim}")


def get_lower_adjacency_matrix(
        cell_complex: CellComplexBRep, dim: int
) -> scipy.sparse.spmatrix:
    return lower_adjacency(cell_complex=cell_complex, dim=dim)


def down_laplacian_matrix(
        cell_complex: CellComplexBRep, rank: int, signed: bool = True, weight=None
) -> scipy.sparse.csr_matrix:
    """
        Same function as toponet but returns the lower laplacian of the cell complex in the correct order.
        """
    if weight is not None:
        raise ValueError("`weight` is not supported in this version")

    if cell_complex.dim >= rank > 0:
        B = get_boundary_matrix(cell_complex, rank)
        L_down = B.transpose() @ B
    else:
        raise ValueError(
            f"Rank should be larger or equal than 1 and <= {cell_complex.dim} (maximal dimension cells), got {rank}."
        )
    if not signed:
        L_down = abs(L_down)
    return L_down


def up_laplacian_matrix(
        cell_complex: CellComplexBRep, rank: int, signed: bool = True
) -> scipy.sparse.csr_matrix:
    """
    Same function as toponet but returns the upper laplacian of the cell complex in the correct order.
    """

    if cell_complex.dim > rank >= 0:
        B_next = get_boundary_matrix(cell_complex, rank + 1)
        L_up = B_next @ B_next.transpose()
    else:
        raise ValueError(
            f"Rank should be larger or equal than 0 and <= {cell_complex.dim - 1} (maximal dimension cells-1), "
            f"got {rank}"
        )
    if not signed:
        L_up = abs(L_up)
    return L_up


def hodge_laplacian_matrix(
        cell_complex: CellComplexBRep, rank: int, signed: bool = True
) -> scipy.sparse.csr_matrix:
    assert cell_complex.dim >= rank >= 0  # No negative dimensional Hodge Laplacian
    if cell_complex.dim > rank >= 0:
        up_laplacian = up_laplacian_matrix(cell_complex, rank, True)
    else:
        up_laplacian = None
    if cell_complex.dim >= rank > 0:
        down_laplacian = down_laplacian_matrix(cell_complex, rank, True)
    else:
        down_laplacian = None
    if up_laplacian is not None and down_laplacian is not None:
        hodge_laplacian = up_laplacian + down_laplacian
    elif up_laplacian is not None:
        hodge_laplacian = up_laplacian
    elif down_laplacian is not None:
        hodge_laplacian = down_laplacian
    else:
        # Dimension is 0 because, if the dimension of the cell complex is one or higher,
        # we have at least lower laplacians. Also, if the dimension is greater than zero,
        # we have at least upper laplacians for all dimensions except for cell_complex.dim, for
        # which we have lower laplacian.
        hodge_laplacian = scipy.sparse.coo_matrix(
            (len(cell_complex.vertices), len(cell_complex.vertices))
        )
    if not signed:
        hodge_laplacian = abs(hodge_laplacian)
    return hodge_laplacian


def get_upper_adjacency_matrix(
        cell_complex: CellComplexBRep, dim: int
) -> scipy.sparse.spmatrix:
    return upper_adjacency(cell_complex=cell_complex, dim=dim)


def get_lower_hodge_laplacian_matrix(
        cell_complex: CellComplexBRep, dim: int
) -> scipy.sparse.spmatrix:
    return down_laplacian_matrix(cell_complex=cell_complex, rank=dim)


def get_upper_hodge_laplacian_matrix(
        cell_complex: CellComplexBRep, dim: int
) -> scipy.sparse.spmatrix:
    return up_laplacian_matrix(cell_complex=cell_complex, rank=dim)


def get_laplacian_matrix(cell_complex: CellComplexBRep, dim: int) -> scipy.sparse.spmatrix:
    return hodge_laplacian_matrix(cell_complex=cell_complex, rank=dim)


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
