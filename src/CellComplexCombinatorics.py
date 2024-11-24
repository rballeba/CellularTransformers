from itertools import chain, combinations

import networkx as nx
import scipy
from toponetx import CellComplex, SimplicialComplex
from toponetx.utils import incidence_to_adjacency

from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from datasets.cv.brep.CombinatoricsBrep import hodge_laplacian_matrix as hodge_lap_brep


def cc_incidence_matrix(
        cell_complex: CellComplex,
        rank: int,
        signed: bool = True,
        index: bool = False,
) -> scipy.sparse.csr_matrix | tuple[dict, dict, scipy.sparse.csr_matrix]:
    """
    Same function as toponet but returns the boundary matrix of the cell complex in the correct order.
    """
    nodelist = cell_complex.nodes  # order simplices as they appear in the cell complex
    if rank == 0:
        A = scipy.sparse.lil_matrix((0, len(nodelist)))
        if index:
            node_index = {node: i for i, node in enumerate(nodelist)}
            if signed:
                return {}, node_index, A.asformat("csr")
            return {}, node_index, abs(A.asformat("csr"))

        if signed:
            return A.asformat("csr")
        return abs(A.asformat("csr"))
    # For rank 1 and 2, we need to have the indices of the vertices.
    node_index = {node: i for i, node in enumerate(nodelist)}
    # edgelist contains edges composed by the indices of the vertices they contain sorted,
    # this is, with the induced orientation by the order of the vertices in the cell complex.
    edgelist = [
        sorted((node_index[e[0]], node_index[e[1]])) for e in cell_complex.edges
    ]
    if rank == 1:
        A = scipy.sparse.lil_matrix((len(nodelist), len(edgelist)))
        for ei, e in enumerate(edgelist):
            (ui, vi) = e[
                       :2
                       ]  # Note that the indices are sorted, so we are orienting the edges
            # by the order of the nodes in the cell complex given by their indices
            A[ui, ei] = -1
            A[vi, ei] = 1
        if index:
            edge_index = {edge: i for i, edge in enumerate(edgelist)}
            if signed:
                return node_index, edge_index, A.asformat("csr")
            return node_index, edge_index, abs(A.asformat("csr"))
        if signed:
            return A.asformat("csr")
        return abs(A.asformat("csr"))
    if rank == 2:
        A = scipy.sparse.lil_matrix((len(edgelist), len(cell_complex.cells)))
        edge_index = {
            tuple(edge): i for i, edge in enumerate(edgelist)
        }  # oriented edges indices
        for celli, cell in enumerate(cell_complex.cells):
            edge_visiting_dic = {}  # this dictionary is cell dependent
            # mainly used to handle the cell complex non-regular case
            for edge in cell.boundary:
                edge_w_indices = (node_index[edge[0]], node_index[edge[1]])
                ei = edge_index[tuple(sorted(edge_w_indices))]
                if ei not in edge_visiting_dic:
                    if edge_w_indices in edge_index:
                        edge_visiting_dic[ei] = 1
                    else:
                        edge_visiting_dic[ei] = -1
                else:
                    if edge in edge_index:
                        edge_visiting_dic[ei] = edge_visiting_dic[ei] + 1
                    else:
                        edge_visiting_dic[ei] = edge_visiting_dic[ei] - 1

                A[ei, celli] = edge_visiting_dic[
                    ei
                ]  # this will update everytime we visit this edge for non-regular cell complexes
                # the regular case can be handled more efficiently :
                # if edge in edge_index:
                #    A[ei, celli] = 1s
                # else:
                #    A[ei, celli] = -1
        if index:
            cell_index = {c.elements: i for i, c in enumerate(cell_complex.cells)}
            if signed:
                return edge_index, cell_index, A.asformat("csr")
            return edge_index, cell_index, abs(A.asformat("csr"))

        if signed:
            return A.asformat("csr")
        return abs(A.asformat("csr"))
    raise ValueError(f"Only dimensions 0, 1 and 2 are supported, got {rank}.")


def hodge_laplacian_matrix(
        cell_complex: CellComplex,
        rank: int,
        signed: bool = True,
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
            (len(cell_complex.nodes), len(cell_complex.nodes))
        )
    if not signed:
        hodge_laplacian = abs(hodge_laplacian)
    return hodge_laplacian


def up_laplacian_matrix(
        cell_complex: CellComplex,
        rank: int,
        signed: bool = True,
) -> scipy.sparse.csr_matrix:
    """
    Same function as toponet but returns the upper laplacian of the cell complex in the correct order.
    """

    if cell_complex.dim > rank >= 0:
        B_next = cc_incidence_matrix(cell_complex, rank + 1)
        L_up = B_next @ B_next.transpose()
    else:
        raise ValueError(
            f"Rank should be larger or equal than 0 and <= {cell_complex.dim - 1} (maximal dimension cells-1), got {rank}"
        )
    if not signed:
        L_up = abs(L_up)
    return L_up


def down_laplacian_matrix(
        cell_complex: CellComplex, rank: int, signed: bool = True, weight=None
) -> scipy.sparse.csr_matrix:
    """
    Same function as toponet but returns the lower laplacian of the cell complex in the correct order.
    """
    if weight is not None:
        raise ValueError("`weight` is not supported in this version")

    if cell_complex.dim >= rank > 0:
        B = cc_incidence_matrix(cell_complex, rank)
        L_down = B.transpose() @ B
    else:
        raise ValueError(
            f"Rank should be larger or equal than 1 and <= {cell_complex.dim} (maximal dimension cells), got {rank}."
        )
    if not signed:
        L_down = abs(L_down)
    return L_down


def lower_adjacency(
        cell_complex: CellComplex, dim: int, s: int = 1
) -> scipy.sparse.spmatrix:
    # A cell is neighbor of itself and all the other cells appearing in the lower hodge laplacian.
    if dim == 0:
        return scipy.sparse.coo_matrix(
            (len(cell_complex.nodes), len(cell_complex.nodes))
        )
    else:
        B = cc_incidence_matrix(cell_complex, dim, signed=False)
        A = incidence_to_adjacency(B, s=s)
        return A.tocoo()


def upper_adjacency(
        cell_complex: CellComplex, dim: int, s: int = 1
) -> scipy.sparse.spmatrix:
    if cell_complex.dim == dim:
        match dim:
            case 0:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.nodes), len(cell_complex.nodes))
                )
            case 1:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.edges), len(cell_complex.edges))
                )
            case 2:
                return scipy.sparse.coo_matrix(
                    (len(cell_complex.cells), len(cell_complex.cells))
                )
    else:
        # A cell is neighbor of itself and all the other cells appearing in the upper hodge laplacian.
        B_T = cc_incidence_matrix(cell_complex, dim + 1, signed=False).transpose()
        A = incidence_to_adjacency(B_T, s=s)
        return A.tocoo()


def compute_hodge_laplacian_matrix(
        t_complex: SimplicialComplex | CellComplex | CellComplexBRep, dim: int, signed=True
):
    # Check type of t_complex
    if isinstance(t_complex, SimplicialComplex):
        return t_complex.hodge_laplacian_matrix(dim, signed=signed)
    elif isinstance(t_complex, CellComplex):
        return hodge_laplacian_matrix(t_complex, dim, signed=signed)
    else:
        # CellComplexBRep
        return hodge_lap_brep(t_complex, dim, signed=signed)


def normalize_laplacian(H: scipy.sparse.spmatrix):
    # We assume that the matrix is a scipy sparse matrix. We normalize by multiplying by D^{-1/2} where D is the
    # diagonal matrix of the Hodge Laplacian H.
    inverse_squared_diagonal = (scipy.sparse.diags(H.diagonal()).sqrt()).power(-1)
    return inverse_squared_diagonal @ H @ inverse_squared_diagonal


def barycentric_subdivision_1_skeleton_cell_complex(c_complex: CellComplex):
    nodes = list(c_complex.nodes)
    edges = list(c_complex.edges)
    cells = list(c_complex.cells)
    map_cells_graph_vertices = {
        cell: graph_vertex for graph_vertex, cell in enumerate(nodes + edges + cells)
    }
    graph = nx.Graph()
    graph.add_nodes_from(range(len(map_cells_graph_vertices)))
    # Add labels to the nodes corresponding to the cells
    nx.set_node_attributes(
        graph, {i: cell for i, cell in enumerate(nodes + edges + cells)}, "cell"
    )
    for edge in edges:
        graph.add_edge(
            map_cells_graph_vertices[edge[0]], map_cells_graph_vertices[edge]
        )
        graph.add_edge(
            map_cells_graph_vertices[edge[1]], map_cells_graph_vertices[edge]
        )
    for cell in cells:
        for vertex in cell.elements:
            graph.add_edge(
                map_cells_graph_vertices[cell], map_cells_graph_vertices[vertex]
            )
        for edge in cell.boundary:
            if edge in map_cells_graph_vertices:
                edge_in_graph = map_cells_graph_vertices[edge]
            else:
                edge_in_graph = map_cells_graph_vertices[edge[::-1]]
            graph.add_edge(map_cells_graph_vertices[cell], edge_in_graph)
    return graph, map_cells_graph_vertices


def barycentric_subdivision_1_skeleton_cell_complex_brep(c_complex: CellComplexBRep):
    nodes = list(c_complex.vertices)
    edges = list(c_complex.edges)
    cells = list(c_complex.faces)
    map_cells_graph_vertices = {
        cell: graph_vertex for graph_vertex, cell in enumerate(nodes + edges + cells)
    }
    graph = nx.Graph()
    graph.add_nodes_from(range(len(map_cells_graph_vertices)))
    # Add labels to the nodes corresponding to the cells
    nx.set_node_attributes(
        graph, {i: cell for i, cell in enumerate(nodes + edges + cells)}, "cell"
    )
    for edge in edges:
        graph.add_edge(
            map_cells_graph_vertices[edge.vertex1], map_cells_graph_vertices[edge]
        )
        graph.add_edge(
            map_cells_graph_vertices[edge.vertex2], map_cells_graph_vertices[edge]
        )
    for cell in cells:
        for edge in cell.edges:
            graph.add_edge(
                map_cells_graph_vertices[cell], map_cells_graph_vertices[edge.vertex1]
            )
            graph.add_edge(
                map_cells_graph_vertices[cell], map_cells_graph_vertices[edge.vertex2]
            )
            graph.add_edge(
                map_cells_graph_vertices[cell], map_cells_graph_vertices[edge]
            )
    return graph, map_cells_graph_vertices


def barycentric_subdivision_1_skeleton_simplicial_complex(s_complex: SimplicialComplex):
    simplices = [frozenset(s) for s in s_complex.simplices]
    map_cells_graph_vertices = {
        cell: graph_vertex for graph_vertex, cell in enumerate(simplices)
    }
    G = nx.Graph()
    G.add_nodes_from(range(len(map_cells_graph_vertices)))
    for simplex in simplices:
        for face in chain.from_iterable(
                combinations(list(simplex), r) for r in range(1, len(simplex))
        ):
            face_as_set = frozenset(face)
            G.add_edge(
                map_cells_graph_vertices[simplex], map_cells_graph_vertices[face_as_set]
            )
    return G, map_cells_graph_vertices
