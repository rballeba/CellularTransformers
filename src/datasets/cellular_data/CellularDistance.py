import networkx as nx
import torch
from jaxtyping import Float
from toponetx import CellComplex

from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from CellComplexCombinatorics import barycentric_subdivision_1_skeleton_cell_complex, \
    barycentric_subdivision_1_skeleton_cell_complex_brep


def cellular_distance_cell_complex(t_complex: CellComplex, max_distance: float = 10000.0) -> dict[int, Float[torch.Tensor, '...']]:
    G, map_cells_graph_vertices = (
        barycentric_subdivision_1_skeleton_cell_complex(t_complex)
    )
    barycentric_shortest_path_distances = dict(nx.all_pairs_shortest_path_length(G))
    distances = {}
    # First we build distance matrices for vertices, then for edges, and finally for faces
    for dim, cells in enumerate([t_complex.nodes, t_complex.edges, t_complex.cells]):
        distances[dim] = torch.zeros((len(cells), len(cells)))
        for i, v1 in enumerate(cells):
            for j, v2 in enumerate(cells):
                if i == j:
                    continue
                else:
                    try:
                        distances[dim][i, j] = barycentric_shortest_path_distances[map_cells_graph_vertices[v1]][
                            map_cells_graph_vertices[v2]]
                    except KeyError:
                        # The two cells are not connected, we set the distance to the maximum. See
                        # https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.shortest_paths.unweighted.all_pairs_shortest_path_length.html
                        distances[dim][i, j] = max_distance
    return distances


def cellular_distance_cell_complex_brep(t_complex: CellComplexBRep, max_distance: float = 10000.0) -> dict[int, Float[torch.Tensor, '...']]:
    G, map_cells_graph_vertices = (
        barycentric_subdivision_1_skeleton_cell_complex_brep(t_complex)
    )
    barycentric_shortest_path_distances = dict(nx.all_pairs_shortest_path_length(G))
    distances = {}
    for dim, cells in enumerate([t_complex.vertices, t_complex.edges, t_complex.faces]):
        distances[dim] = torch.zeros((len(cells), len(cells)))
        match dim:
            case 0:
                cells_to_index = t_complex.vertex_to_index
            case 1:
                cells_to_index = t_complex.edge_to_index
            case 2:
                cells_to_index = t_complex.face_to_index
            case _:
                raise ValueError(f"Invalid dimension {dim}")
        for c1 in cells:
            for c2 in cells:
                i, j = cells_to_index[c1], cells_to_index[c2]
                if i == j:
                    continue
                else:
                    try:
                        distances[dim][i, j] = barycentric_shortest_path_distances[map_cells_graph_vertices[c1]][
                            map_cells_graph_vertices[c2]]
                    except KeyError:
                        # The two cells are not connected, we set the distance to the maximum. See
                        # https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.shortest_paths.unweighted.all_pairs_shortest_path_length.html
                        distances[dim][i, j] = max_distance
    return distances


def cellular_distance(t_complex: CellComplex | CellComplexBRep) -> dict[int, Float[torch.Tensor, '...']]:
    if isinstance(t_complex, CellComplex):
        return cellular_distance_cell_complex(t_complex)
    elif isinstance(t_complex, CellComplexBRep):
        return cellular_distance_cell_complex_brep(t_complex)
    else:
        raise ValueError(f"Invalid type {type(t_complex)}")
