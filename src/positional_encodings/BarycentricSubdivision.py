from itertools import chain, combinations

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from jaxtyping import Float
from toponetx import CellComplex
from toponetx.classes import SimplicialComplex, CellComplex

from MathUtils import eigenvectors_smallest_k_eigenvalues
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from positional_encodings.BasePositionalEncodings import BasePositionalEncodings
from positional_encodings.RandomWalks import generate_pe_from_transition_matrix


def barycentric_subdivision_positional_encoding(
        t_complex: SimplicialComplex | CellComplex | CellComplexBRep,
        length_pos_enc: int,
        padding=False,
):
    H, map_cells_graph_vertices = get_barycentric_subdivision_graph_laplacian(
        t_complex, normalize=True
    )
    n = H.shape[0]
    if not padding and n <= length_pos_enc:
        assert (
                "the number of eigenvectors k must be smaller than the number of "
                + f"simplices or cells in the complex n, {length_pos_enc} and {n} detected."
        )
    ev = eigenvectors_smallest_k_eigenvalues(H, length_pos_enc)
    if isinstance(t_complex, CellComplex) or isinstance(t_complex, CellComplexBRep):
        return _extract_positional_encodings_from_matrix_rows(
            t_complex, ev, map_cells_graph_vertices
        )
    else:
        raise NotImplementedError


def barycentric_subdivision_random_walk_positional_encoding(
        t_complex: SimplicialComplex | CellComplex | CellComplexBRep, length_pos_enc: int
):
    if isinstance(t_complex, CellComplex):
        G, map_cells_graph_vertices = barycentric_subdivision_1_skeleton_cell_complex(
            t_complex
        )
    elif isinstance(t_complex, CellComplexBRep):
        G, map_cells_graph_vertices = barycentric_subdivision_1_skeleton_cell_complex_brep(
            t_complex
        )
    else:
        G, map_cells_graph_vertices = (
            barycentric_subdivision_1_skeleton_simplicial_complex(t_complex)
        )
    A = nx.adjacency_matrix(G)
    D = sp.diags(
        np.array(
            [
                0.0 if np.isclose(G.degree[i], 0) else G.degree[i] ** (-1)
                for i in range(G.number_of_nodes())
            ]
        ),
        format="csr",
    )
    RW = A @ D
    random_walk_probs = generate_pe_from_transition_matrix(RW, length_pos_enc)
    if isinstance(t_complex, CellComplex) or isinstance(t_complex, CellComplexBRep):
        return _extract_positional_encodings_from_matrix_rows(
            t_complex, random_walk_probs, map_cells_graph_vertices
        )
    else:
        raise NotImplementedError


def _extract_positional_encodings_from_matrix_rows(
        cell_complex, m_rows_as_pe, map_cells_graph_vertices
):
    if isinstance(cell_complex, CellComplexBRep):
        nodes = list(cell_complex.vertices)
        edges = list(cell_complex.edges)
        cells = list(cell_complex.faces)
    elif isinstance(cell_complex, CellComplex):
        nodes = list(cell_complex.nodes)
        edges = list(cell_complex.edges)
        cells = list(cell_complex.cells)
    else:
        raise NotImplementedError
    positional_encodings = []
    vertices_pe = [
        m_rows_as_pe[map_cells_graph_vertices[cell]] for cell in nodes
    ]
    vertices_pe = np.stack(vertices_pe, axis=0)
    positional_encodings.append(vertices_pe)
    if cell_complex.dim >= 1:
        edges_pe = [
            m_rows_as_pe[map_cells_graph_vertices[edge]] for edge in edges
        ]
        edges_pe = np.stack(edges_pe, axis=0)
        positional_encodings.append(edges_pe)
    if cell_complex.dim >= 2:
        faces_pe = [
            m_rows_as_pe[map_cells_graph_vertices[face]] for face in cells
        ]
        faces_pe = np.stack(faces_pe, axis=0)
        positional_encodings.append(faces_pe)
    return positional_encodings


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


def get_barycentric_subdivision_graph_laplacian(
        t_complex: SimplicialComplex | CellComplex | CellComplexBRep, normalize=False
):
    if isinstance(t_complex, CellComplex):
        G, map_cells_graph_vertices = barycentric_subdivision_1_skeleton_cell_complex(
            t_complex
        )
    elif isinstance(t_complex, CellComplexBRep):
        G, map_cells_graph_vertices = barycentric_subdivision_1_skeleton_cell_complex_brep(
            t_complex
        )
    else:
        G, map_cells_graph_vertices = (
            barycentric_subdivision_1_skeleton_simplicial_complex(t_complex)
        )
    if normalize:
        H = nx.normalized_laplacian_matrix(G)
    else:
        H = nx.laplacian_matrix(G)
    return H, map_cells_graph_vertices


class BarycentricSubdivisionRandomWalkPE(BasePositionalEncodings):
    def generate_positional_encodings(
            self,
            t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
            length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        pes = barycentric_subdivision_random_walk_positional_encoding(
            t_complex=t_complex, length_pos_enc=length_positional_encodings
        )
        pe = {i: torch.tensor(pes[i], dtype=torch.float32) for i in range(len(pes))}
        return pe


class BarycentricSubdivisionEigenvectorsPE(BasePositionalEncodings):
    def generate_positional_encodings(
            self,
            t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
            length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        pes = barycentric_subdivision_positional_encoding(
            t_complex=t_complex, length_pos_enc=length_positional_encodings
        )
        pe = {i: torch.tensor(pes[i], dtype=torch.float32) for i in range(len(pes))}
        return pe


def cellular_distance_cell_complex(t_complex: CellComplex) -> dict[int, Float[torch.Tensor, '...']]:
    G, map_cells_graph_vertices = (
        barycentric_subdivision_1_skeleton_cell_complex(t_complex)
    )
    barycentric_shortest_path_distances = dict(nx.all_pairs_shortest_path_length(G))
    distances = {}
    # First we build distance matrices for vertices, then for edges, and finally for faces
    for dim, simplices in enumerate([t_complex.nodes, t_complex.edges, t_complex.cells]):
        distances[dim] = torch.zeros((len(simplices), len(simplices)))
        for i, v1 in enumerate(simplices):
            for j, v2 in enumerate(simplices):
                if i == j:
                    continue
                if i < j:
                    distances[dim][i, j] = barycentric_shortest_path_distances[map_cells_graph_vertices[v1]][
                        map_cells_graph_vertices[v2]]
                else:
                    distances[dim][i, j] = distances[dim][j, i]
    return distances


def cellular_distance_cell_complex_brep(t_complex: CellComplexBRep) -> dict[int, Float[torch.Tensor, '...']]:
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
                if i < j:
                    distances[dim][i, j] = barycentric_shortest_path_distances[map_cells_graph_vertices[c1]][
                        map_cells_graph_vertices[c2]]
                else:
                    distances[dim][i, j] = distances[dim][j, i]
    return distances


def cellular_distance(t_complex: CellComplex | CellComplexBRep) -> dict[int, Float[torch.Tensor, '...']]:
    if isinstance(t_complex, CellComplex):
        return cellular_distance_cell_complex(t_complex)
    elif isinstance(t_complex, CellComplexBRep):
        return cellular_distance_cell_complex_brep(t_complex)
    else:
        raise ValueError(f"Invalid type {type(t_complex)}")
