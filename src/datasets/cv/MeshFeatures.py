from toponetx.classes import SimplicialComplex

import numpy as np
import torch


def compute_edge_length_squared(x_a, x_b):
    diff = x_a - x_b
    dist = np.sum(diff * diff)
    return dist


def unit_vector(vector):
    """Returns the unit vector of the vector."""
    return vector / np.linalg.norm(vector)


def angle_between(v1, v2):
    """Returns the angle in radians between vectors 'v1' and 'v2'::

    >>> angle_between((1, 0, 0), (0, 1, 0))
    1.5707963267948966
    >>> angle_between((1, 0, 0), (1, 0, 0))
    0.0
    >>> angle_between((1, 0, 0), (-1, 0, 0))
    3.141592653589793
    """
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))


def compute_edge_features(cmplex, __mesh):
    hl_to_trimesh_face_id = {}
    faces = []
    for f in __mesh.faces:
        combinatorial_f = sorted(f)
        faces.append(combinatorial_f)
        hl_to_trimesh_face_id[tuple(combinatorial_f)] = len(hl_to_trimesh_face_id)

    edge_features = {}
    edge_to_simplex_id = {}
    for i, e in enumerate(cmplex.skeleton(1)):
        edge_key = tuple(sorted(e))
        edge_to_simplex_id[edge_key] = i
        edge_features[edge_key] = []

    for i, f_adj in enumerate(__mesh.face_adjacency):
        f = __mesh.faces[f_adj]
        f1 = set(f[0])
        f2 = set(f[1])
        f1_key = tuple(sorted(f1))
        f2_key = tuple(sorted(f2))
        edge_key = tuple(sorted(list(f1.intersection(f2))))
        vid_unshared = sorted(list(f1.symmetric_difference(f2)))
        dh_angle = __mesh.face_adjacency_angles[i]

        area_ABC = __mesh.area_faces[hl_to_trimesh_face_id[f1_key]]
        area_ABD = __mesh.area_faces[hl_to_trimesh_face_id[f2_key]]
        v_a = __mesh.vertices[edge_key[0]]
        v_b = __mesh.vertices[edge_key[1]]
        if vid_unshared[0] not in f1:
            vid_unshared[0], vid_unshared[1] = vid_unshared[1], vid_unshared[0]

        v_c = __mesh.vertices[vid_unshared[0]]
        v_d = __mesh.vertices[vid_unshared[1]]

        e_ab = compute_edge_length_squared(v_a, v_b)
        e_bc = compute_edge_length_squared(v_b, v_c)
        e_ca = compute_edge_length_squared(v_c, v_a)
        e_bd = compute_edge_length_squared(v_b, v_d)
        e_ad = compute_edge_length_squared(v_a, v_d)

        CA = v_a - v_c
        CB = v_b - v_c

        DA = v_a - v_d
        DB = v_b - v_d

        angle1 = angle_between(CA, CB)

        angle2 = angle_between(DA, DB)

        edge_ratio_ab_1 = e_ab / (2.0 * area_ABC)
        edge_ratio_bc = e_bc / (2.0 * area_ABC)
        edge_ratio_ca = e_ca / (2.0 * area_ABC)
        edge_ratio_ab_2 = e_ab / (2.0 * area_ABD)
        edge_ratio_bd = e_bd / (2.0 * area_ABD)
        edge_ratio_ad = e_ad / (2.0 * area_ABD)
        edge_span = __mesh.face_adjacency_span[i]
        aaa = [angle1, angle2]
        bbb = [edge_ratio_ab_1, edge_ratio_ab_2]

        edge_features[edge_key] = (
                [dh_angle, edge_span]
                + aaa
                + bbb
                + [edge_ratio_bc, edge_ratio_ca, edge_ratio_bd, edge_ratio_ad]
        )
        assert len(edge_features[edge_key]) == 10

    e_f = [edge_features[edge_key] for edge_key in edge_features]

    return e_f


def get_edge_faces(faces):
    edge_count = 0
    edge_faces = []
    edge2keys = dict()
    for face_id, face in enumerate(faces):
        for i in range(3):
            cur_edge = tuple(sorted((face[i], face[(i + 1) % 3])))
            if cur_edge not in edge2keys:
                edge2keys[cur_edge] = edge_count
                edge_count += 1
                edge_faces.append(np.array([cur_edge[0], cur_edge[1], -1, -1]))
            edge_key = edge2keys[cur_edge]
            if edge_faces[edge_key][2] == -1:
                edge_faces[edge_key][2] = face_id
            else:
                edge_faces[edge_key][3] = face_id
    return edge_count, np.array(edge_faces), edge2keys


def compute_vertex_features(cmplex, __mesh):
    node_id = list(
        (v[0] for v in cmplex.skeleton(0))
    )  # Vertices in the same order they appear in the skeleton.
    v_pos = [
        __mesh.vertices[v] for v in node_id
    ]  # Vertices in the same order they appear in the skeleton.
    v_normals = [
        __mesh.vertex_normals[v] for v in node_id
    ]  # normals have unit length, so they are normalized.
    v_pos_t = np.array(v_pos)
    v_normals = np.array(v_normals)
    v_f = np.concatenate([v_pos_t, v_normals], axis=1)
    return v_f


def compute_face_features(cmplex, __mesh, face_2_id):
    f_area = [
        __mesh.area_faces[face_2_id[tuple(sorted(list(face_from_hl)))]]
        for face_from_hl in cmplex.skeleton(2)
    ]

    f_area = np.array(f_area)
    f_area = f_area / f_area.sum()
    face_normals = [
        __mesh.face_normals[face_2_id[tuple(sorted(list(face_from_hl)))]]
        for face_from_hl in cmplex.skeleton(2)
    ]
    f_n = np.array(face_normals)
    face_angles = [
        __mesh.face_angles[face_2_id[tuple(sorted(list(face_from_hl)))]]
        for face_from_hl in cmplex.skeleton(2)
    ]
    face_angles = np.array(face_angles)
    t_f = np.concatenate([f_area.reshape(-1, 1), f_n, face_angles], axis=1)
    return t_f


def angle_between_vectors(v1, v2):
    v1_u = v1 / np.linalg.norm(v1)
    v2_u = v2 / np.linalg.norm(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))


def get_triangle_features(triangle):
    """
    :param triangle: A 3x3 numpy array, where each row is a vertex of the triangle.
    :return: The area of the triangle and the normal vector.
    """
    v1, v2, v3 = triangle
    normal = np.cross(v2 - v1, v3 - v1)
    area = np.linalg.norm(normal) / 2.0
    angle_v1v2_v1v3 = angle_between_vectors(v2 - v1, v3 - v1)
    angle_v1v2_v3v2 = angle_between_vectors(v1 - v2, v3 - v2)
    angle_three_v1v3_v2v3 = angle_between_vectors(v1 - v3, v2 - v3)
    return np.concatenate(
        (
            normal,
            np.array([area, angle_v1v2_v1v3, angle_v1v2_v3v2, angle_three_v1v3_v2v3]),
        ),
        axis=0,
    )


def generate_features_single_simplicial_complex_reconstructed(simplicial_complex):
    node_signals, edge_signals, face_signals = [], [], []
    for simplex in simplicial_complex.simplices:
        match len(simplex):
            case 1:
                node_signals.append(
                    np.concatenate(
                        (
                            simplicial_complex[simplex]["position"],
                            simplicial_complex[simplex]["normal"],
                        ),
                        axis=0,
                    )
                )
            case 2:
                edge_signals.append([simplicial_complex[simplex]["weight"]])
            case 3:
                face_signals.append(
                    get_triangle_features(
                        [simplicial_complex[v]["position"] for v in simplex]
                    )
                )
    return (
        np.stack(node_signals, dtype=np.float32),
        np.array(edge_signals, dtype=np.float32),
        np.stack(face_signals, dtype=np.float32),
    )


def compute_features_single_simplicial_complex(
        simplicial_complex: SimplicialComplex,
) -> tuple[np.array, np.array, np.array]:
    sc_trimesh = simplicial_complex.to_trimesh()
    faces = sc_trimesh.faces
    face_2_id = {tuple(sorted(face)): i for i, face in enumerate(faces)}
    node_features = compute_vertex_features(simplicial_complex, sc_trimesh)
    edge_features = compute_edge_features(simplicial_complex, sc_trimesh)
    face_features = compute_face_features(simplicial_complex, sc_trimesh, face_2_id)
    return node_features, edge_features, face_features


def assign_features_single_simplicial_complex(
        simplicial_complex: SimplicialComplex,
) -> SimplicialComplex:
    node_features, edge_features, face_features = compute_features_single_simplicial_complex(
        simplicial_complex
    )
    for i, node in enumerate(simplicial_complex.skeleton(0)):
        simplicial_complex[node]["x"] = torch.tensor(node_features[i], dtype=torch.float32)
    for i, edge in enumerate(simplicial_complex.skeleton(1)):
        simplicial_complex[edge]["x"] = torch.tensor(edge_features[i], dtype=torch.float32)
    for i, face in enumerate(simplicial_complex.skeleton(2)):
        simplicial_complex[face]["x"] = torch.tensor(face_features[i], dtype=torch.float32)
    return simplicial_complex
