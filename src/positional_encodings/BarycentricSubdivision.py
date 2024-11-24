import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch
from jaxtyping import Float
from toponetx.classes import SimplicialComplex, CellComplex

from CellComplexCombinatorics import barycentric_subdivision_1_skeleton_cell_complex, \
    barycentric_subdivision_1_skeleton_cell_complex_brep, barycentric_subdivision_1_skeleton_simplicial_complex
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
