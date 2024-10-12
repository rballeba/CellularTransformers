from functools import total_ordering
from typing import Optional, Any

import torch
from OCC.Extend import TopologyUtils
from jaxtyping import Float

from datasets.cv.brep.BRepNetExtractor import BRepNetExtractor


@total_ordering
class VertexBRep:
    def __init__(self, id: int):
        self.id = id

    def __eq__(self, other: "VertexBRep"):
        if not isinstance(other, VertexBRep):
            return NotImplemented
        return self.id == other.id

    def __lt__(self, other: "VertexBRep"):
        if not isinstance(other, VertexBRep):
            return NotImplemented
        return self.id < other.id

    def __repr__(self):
        return f"Vertex with id: {self.id}"

    def __hash__(self):
        return hash(f'vertexBrep' + str(self.id))


@total_ordering
class EdgeBRep:
    def __init__(self, id: int, vertex1: VertexBRep, vertex2: Optional[VertexBRep]):
        self.id = id
        self.vertex1 = vertex1
        self.vertex2 = vertex1 if vertex2 is None else vertex2

    def __eq__(self, other: "EdgeBRep"):
        if not isinstance(other, EdgeBRep):
            return NotImplemented
        return self.id == other.id

    def __lt__(self, other: "EdgeBRep"):
        if not isinstance(other, EdgeBRep):
            return NotImplemented
        return self.id < other.id

    def __repr__(self):
        return f"Edge with id: {self.id} and vertices: {self.vertex1}, {self.vertex2}"

    def __hash__(self):
        return hash(f'edgeBrep' + str(self.id) + str(self.vertex1.id) + str(self.vertex2.id))


class FaceBRep:
    def __init__(self, id: int, edges: list[EdgeBRep]):
        self.id = id
        self.edges = edges

    def __eq__(self, other: "FaceBRep"):
        if not isinstance(other, FaceBRep):
            return NotImplemented
        return self.id == other.id

    def __lt__(self, other: "FaceBRep"):
        if not isinstance(other, FaceBRep):
            return NotImplemented
        return self.id < other.id

    def __hash__(self):
        return hash(f'faceBrep' + str(self.id) + ''.join([str(edge.id) for edge in self.edges]))

    def __repr__(self):
        return f"Face with id: {self.id} and edges: {self.edges}"


class CellComplexBRep:
    def __init__(self, vertices: list[VertexBRep], edges: list[EdgeBRep], faces: list[FaceBRep],
                 vertex_signals: dict[VertexBRep, Float[torch.Tensor, "1 num_features_vertices"]],
                 edge_signals: Optional[dict[EdgeBRep, Float[torch.Tensor, "1 num_features_edges"]]],
                 face_signals: Optional[dict[FaceBRep, Float[torch.Tensor, "1 num_features_faces"]]]):
        assert edge_signals is None or len(edge_signals) == len(
            edges), "Number of edge signals must match number of edges"
        assert face_signals is None or len(face_signals) == len(
            faces), "Number of face signals must match number of faces"
        self.vertices = sorted(vertices)
        self.edges = sorted(edges)
        self.faces = sorted(faces)
        self.vertex_to_index = {v: i for i, v in enumerate(self.vertices)}
        self.edge_to_index = {e: i for i, e in enumerate(self.edges)}
        self.face_to_index = {f: i for i, f in enumerate(self.faces)}
        self.vertex_signals = vertex_signals
        self.edge_signals = edge_signals
        self.face_signals = face_signals
        self.vertex_signals_block = None
        self.edge_signals_block = None
        self.face_signals_block = None
        self.process_signals(vertex_signals, edge_signals, face_signals)
        self.orientations = self.get_orientations()
        self.boundary_matrices = {dim: self.get_boundary_matrix(dim)
                                  for dim in range(1, 3)}
        self.incidence_matrices = {dim: self.get_incidence_matrix(dim)
                                   for dim in range(1, 3)}

    def __repr__(self):
        return f"Cell complex with {len(self.vertices)} vertices, {len(self.edges)} edges and {len(self.faces)} faces"

    def process_signals(self,
                        vertex_signals: dict[VertexBRep, Float[torch.Tensor, "1 num_features_vertices"]],
                        edge_signals: Optional[dict[EdgeBRep, Float[torch.Tensor, "1 num_features_edges"]]],
                        face_signals: Optional[dict[FaceBRep, Float[torch.Tensor, "1 num_features_faces"]]]):
        self.vertex_signals_block = torch.stack([vertex_signals[vid] for vid in self.vertices])
        if edge_signals is not None:
            self.edge_signals_block = torch.stack([edge_signals[eid] for eid in self.edges])
        if face_signals is not None:
            self.face_signals_block = torch.stack([face_signals[fid] for fid in self.faces])

    @property
    def dim(self) -> int:
        if len(self.faces) > 0:
            return 2
        if len(self.edges) > 0:
            return 1
        return 0

    def get_boundary_matrix(self, dim: int) -> torch.Tensor:
        assert 0 < dim < 3, "Invalid dimension, must be between 1 and 2, both included."
        assert self.dim >= dim, "The cell complex has a dimension lower than the requested boundary matrix dimension."
        if dim == 1:
            mat = torch.zeros((len(self.vertices), len(self.edges)))
            for orientation in self.orientations[0]:
                edge, vertex = orientation
                i, j = self.vertex_to_index[vertex], self.edge_to_index[edge]
                mat[i, j] = self.orientations[0][orientation]
        else:
            mat = torch.zeros((len(self.edges), len(self.faces)))
            for orientation in self.orientations[1]:
                face, edge = orientation
                i, j = self.edge_to_index[edge], self.face_to_index[face]
                mat[i, j] = self.orientations[1][orientation]
        return mat

    def get_incidence_matrix(self, dim: int) -> torch.Tensor:
        assert 0 < dim < 3, "Invalid dimension, must be between 1 and 2, both included."
        assert self.dim >= dim, "The cell complex has a dimension lower than the requested incidence matrix dimension."
        if dim == 1:
            mat = torch.zeros((len(self.vertices), len(self.edges)))
            for edge in self.edges:
                i, j = self.vertex_to_index[edge.vertex1], self.vertex_to_index[edge.vertex2]
                mat[i, self.edge_to_index[edge]] = 1
                mat[j, self.edge_to_index[edge]] = 1
        else:
            mat = torch.zeros((len(self.edges), len(self.faces)))
            for face in self.faces:
                for edge in face.edges:
                    mat[self.edge_to_index[edge], self.face_to_index[face]] = 1
        return mat

    def get_orientations(self):
        orientations = [dict(), dict()]
        # First, we get the orientations for vertex_edges
        for edge in self.edges:
            orientations[0][(edge, edge.vertex1)] = 1
            if edge.vertex1 != edge.vertex2:
                orientations[0][(edge, edge.vertex2)] = -1
        # Now, we get the orientations for edge_faces
        for face in self.faces:
            # Edge case if we have only one or two edges.
            if len(face.edges) == 1:
                orientations[1][(face, face.edges[0])] = 1
            elif len(face.edges) == 2:
                cycle = [face.edges[0].vertex1, face.edges[0].vertex2]
                orientations[1][(face, face.edges[0])] = 1
                if face.edges[1].vertex1 == cycle[0]:
                    orientations[1][(face, face.edges[1])] = -1
                else:
                    orientations[1][(face, face.edges[1])] = 1
            else:
                # length > 3, no self-loops
                cycle = [face.edges[0].vertex1, face.edges[0].vertex2]
                for i in range(1, len(face.edges)):
                    if face.edges[i].vertex1 == cycle[-1]:
                        cycle.append(face.edges[i].vertex2)
                    else:
                        cycle.append(face.edges[i].vertex1)
                for i, edge in enumerate(face.edges):
                    if edge.vertex1 == cycle[i]:
                        orientations[1][(face, edge)] = 1
                    else:
                        orientations[1][(face, edge)] = -1
        return orientations


def generate_enumerated_cell_complex(processed_extractor: BRepNetExtractor) -> CellComplexBRep:
    body = processed_extractor.body
    top_exp = TopologyUtils.TopologyExplorer(body, ignore_orientation=True)
    # Let's create a combinatorial complex with this:
    cells = [dict()]
    orientations_indices = [dict(), dict()]
    # First, we add vertices
    for i, vertex in enumerate(top_exp.vertices()):
        cells[0][vertex] = i
    # Now, we add edges
    cells.append(dict())
    for e, edge in enumerate(top_exp.edges()):
        vertices = list(top_exp.vertices_from_edge(edge))
        vertices_indices = []
        found = False
        for vertex in vertices:
            for v in top_exp.vertices():
                if v.IsSame(vertex):
                    orientations_indices[0][(e, cells[0][v])] = v.Orientation()
                    vertices_indices.append(cells[0][v])
                    found = True
                    break
        if not found:
            raise ValueError("Vertex not found")

        if len(vertices_indices) == 1:
            i, j = vertices_indices[0], vertices_indices[0]
        else:
            i, j = vertices_indices
        cells[1][edge] = (e, i, j)  # edge, vertex1, vertex2
    # Now, we add faces
    cells.append(dict())
    for f, face in enumerate(top_exp.faces()):
        edges = list(top_exp.edges_from_face(face))
        edge_indices = []
        found = False
        for edge in edges:
            for e in top_exp.edges():
                if e.IsSame(edge):
                    orientations_indices[1][(f, cells[1][e][0])] = e.Orientation()
                    edge_indices.append(cells[1][e][0])
                    found = True
                    break
        if not found:
            raise ValueError("Edge not found")
        cells[2][face] = (f, edge_indices)
    # Now let's create a BRep Cell Complex.
    # Vertices
    vert_brep_and_topo = {v: VertexBRep(i) for v, i in cells[0].items()}
    vertices = [vert_brep_and_topo[v] for v in cells[0]]
    vertex_index_to_brep = {vid: vert_brep_and_topo[v] for v, vid in cells[0].items()}
    # Edges
    edges_brep_and_topo = {e: EdgeBRep(eid, vertex_index_to_brep[i], vertex_index_to_brep[j]) for e, (eid, i, j) in
                           cells[1].items()}
    edges = [edges_brep_and_topo[e] for e in cells[1]]
    edge_index_to_brep = {eid: edges_brep_and_topo[e] for e, (eid, i, j) in cells[1].items()}
    # Faces
    faces_brep_and_topo = {f: FaceBRep(fid, [edge_index_to_brep[e] for e in edge_indices]) for f, (fid, edge_indices) in
                           cells[2].items()}
    faces = [faces_brep_and_topo[f] for f in cells[2]]
    # Get the signals
    # Vertex signals
    vertex_signals = dict()
    for vertex in vert_brep_and_topo:
        for v in processed_extractor.vertex_features:
            if vertex.IsSame(v):
                vertex_signals[vert_brep_and_topo[vertex]] = torch.from_numpy(
                    processed_extractor.vertex_features[v]).to(torch.float32)
                break
    # Edge signals
    edge_signals = dict()
    if len(cells[1]) > 0:
        for edge in edges_brep_and_topo:
            for e in processed_extractor.edge_features:
                if edge.IsSame(e):
                    edge_signals[edges_brep_and_topo[edge]] = torch.from_numpy(processed_extractor.edge_features[e]).to(
                        torch.float32)
                    break
    else:
        edge_signals = None
    # Face signals
    face_signals = dict()
    if len(cells[2]) > 0:
        for face in faces_brep_and_topo:
            for f in processed_extractor.face_features:
                if face.IsSame(f):
                    face_signals[faces_brep_and_topo[face]] = torch.from_numpy(processed_extractor.face_features[f]).to(
                        torch.float32)
                    break
    else:
        face_signals = None
    brep_cell_complex = CellComplexBRep(vertices=vertices, edges=edges, faces=faces,
                                        vertex_signals=vertex_signals,
                                        edge_signals=edge_signals,
                                        face_signals=face_signals)
    return brep_cell_complex
