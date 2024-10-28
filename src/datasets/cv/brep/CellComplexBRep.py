from functools import total_ordering
from typing import Optional

import torch
from OCC.Core.TopAbs import (
    TopAbs_FACE,
    TopAbs_EDGE,
    TopAbs_VERTEX, TopAbs_FORWARD, TopAbs_REVERSED
)
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods, topods_Vertex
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
        return f"{self.id}"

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
        return f"({self.vertex1}, {self.vertex2})"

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
        return f"{self.edges}"


class CellComplexBRep:
    def __init__(self, vertices: list[VertexBRep], edges: list[EdgeBRep], faces: list[FaceBRep],
                 vertex_signals: dict[VertexBRep, Float[torch.Tensor, "1 num_features_vertices"]],
                 edge_signals: Optional[dict[EdgeBRep, Float[torch.Tensor, "1 num_features_edges"]]],
                 face_signals: Optional[dict[FaceBRep, Float[torch.Tensor, "1 num_features_faces"]]],
                 boundary_coefficients: tuple[dict[tuple[FaceBRep, EdgeBRep], int],
                 dict[tuple[EdgeBRep, VertexBRep], int]]):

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
        self.boundary_coefficients = boundary_coefficients
        self.boundary_matrices = {dim: self.get_boundary_matrix(dim)
                                  for dim in range(1, 3)}
        self.incidence_matrices = {dim: self.get_incidence_matrix(dim)
                                   for dim in range(1, 3)}
        # Create the shape
        self.shape = None
        self.create_shape()

    def create_shape(self):
        self.shape = [len(self.vertices)]
        if len(self.edges) > 0:
            self.shape.append(len(self.edges))
        if len(self.faces) > 0:
            self.shape.append(len(self.faces))
        self.shape = tuple(self.shape)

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
            for orientation in self.boundary_coefficients[0]:
                edge, vertex = orientation
                i, j = self.vertex_to_index[vertex], self.edge_to_index[edge]
                mat[i, j] = self.boundary_coefficients[0][orientation]
        else:
            mat = torch.zeros((len(self.edges), len(self.faces)))
            for orientation in self.boundary_coefficients[1]:
                face, edge = orientation
                i, j = self.edge_to_index[edge], self.face_to_index[face]
                mat[i, j] = self.boundary_coefficients[1][orientation]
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


def generate_enumerated_cell_complex(processed_extractor: BRepNetExtractor) \
        -> tuple[CellComplexBRep, dict[FaceBRep, int]]:
    body = processed_extractor.body
    top_exp = TopologyUtils.TopologyExplorer(body, ignore_orientation=True)
    # Let's create a combinatorial complex with this:
    cells = [dict()]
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
    # Get the boundary coefficients
    boundary_coefficients = (dict(), dict())
    # Incidences for dim 1 -> dim 0
    for edge, edge_brep in edges_brep_and_topo.items():
        if edge_brep.vertex1 == edge_brep.vertex2:
            # Loop edge
            boundary_coefficients[0][(edge_brep, edge_brep.vertex1)] = 0
            continue
        vertex_explorer = TopExp_Explorer(edge, TopAbs_VERTEX)
        different_vertices = set()
        while vertex_explorer.More():
            vertex = topods_Vertex(vertex_explorer.Current())
            # Look for the correct vertex
            found = False
            for v, vid in cells[0].items():
                if v.IsSame(vertex):
                    if edge_brep.vertex1 == vertex_index_to_brep[vid]:
                        boundary_coefficients[0][(edge_brep, vertex_index_to_brep[vid])] = 1
                    elif edge_brep.vertex2 == vertex_index_to_brep[vid]:
                        boundary_coefficients[0][(edge_brep, vertex_index_to_brep[vid])] = -1
                    else:
                        raise ValueError("Invalid vertex")
                    found = True
                    break
                    # Same vertex
            if not found:
                raise ValueError("Vertex not found")
            vertex_explorer.Next()
    # Incidences for dim 2 -> dim 1
    for face, face_brep in faces_brep_and_topo.items():
        # The first step is to build the fundamental polygon of the face. For this, we will store the edges in the wire
        # order as a tuple with the edge index and the orientation of the edge relative to the face.
        all_edges_ids = set()
        wire = []
        wire_explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while wire_explorer.More():
            # Find the correct edge and add it to the all_edges_id and wire
            found = False
            for e, (eid, i, j) in cells[1].items():
                if e.IsSame(wire_explorer.Current()):
                    all_edges_ids.add(eid)
                    wire.append((eid, wire_explorer.Current().Orientation()))
                    found = True
                    break
            if not found:
                raise ValueError("Edge not found")
            wire_explorer.Next()
        # Now we process properly the wire
        for eid in all_edges_ids:
            # First, we collapse the wire removing all the tuples that do not contain eid
            collapsed_wire = [t for t in wire if t[0] == eid]
            # Now, we simply sum the orientations
            orientation = 0
            for _, o in collapsed_wire:
                if o == TopAbs_FORWARD:
                    orientation += 1
                elif o == TopAbs_REVERSED:
                    orientation -= 1
                else:
                    raise ValueError("Invalid orientation")
            # Now we add the boundary coefficient
            boundary_coefficients[1][(face_brep, edge_index_to_brep[eid])] = orientation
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
    # Now get the labels for the faces
    face_labels = dict()
    for face in faces_brep_and_topo:
        found = False
        for f in processed_extractor.face_labels:
            if face.IsEqual(f):
                face_labels[faces_brep_and_topo[face]] = processed_extractor.face_labels[f]
                found = True
                break
        if not found:
            raise ValueError("Face not found")
    brep_cell_complex = CellComplexBRep(vertices=vertices, edges=edges, faces=faces,
                                        vertex_signals=vertex_signals,
                                        edge_signals=edge_signals,
                                        face_signals=face_signals,
                                        boundary_coefficients=boundary_coefficients)
    return brep_cell_complex, face_labels
