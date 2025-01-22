import os
import pickle
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.cellular_data.Neighborhoods import get_all_neighborhood_matrices
from positional_encodings.PositionalEncodings import get_positional_encodings, PositionalEncodingsType
from utils import create_folders_if_needed


def get_node_features(cell_complex):
    return torch.stack(
        [
            torch.from_numpy(cell_complex.nodes[vertex]["x"].astype(np.float32))
            for vertex in cell_complex.nodes
        ],
        dim=0,
    )


def get_edge_features(cell_complex):
    if cell_complex.dim == 0:
        return None
    return torch.stack(
        [
            torch.from_numpy(cell_complex.edges[edge]["x"].astype(np.float32))
            for edge in cell_complex.edges
        ],
        dim=0,
    )


def get_face_features(cell_complex):
    if cell_complex.dim < 2:
        return None
    face_features = [
        torch.from_numpy(
            cell_complex.cells[cell]["signals"].astype(np.float32)
        )
        for cell in cell_complex.cells
    ]
    return face_features


def get_features(cell_complex):
    features = dict()
    features[0] = get_node_features(cell_complex)
    if cell_complex.dim > 0:
        features[1] = get_edge_features(cell_complex)
    if cell_complex.dim > 1:
        features[2] = get_face_features(cell_complex)
    return features


class InDiskFromGraphDataset(BaseDataset):
    def __init__(
            self,
            dataset_modality: DataModality,
            dim_positional_encodings=8,
            save_dir="./data",
            positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
    ):
        super().__init__(task_modality=TaskModality.WHOLE_INPUT_MULTICLASS_CLASSIFICATION,
                         dataset_modality=dataset_modality)
        self.len = None
        self.dim_positional_encodings = dim_positional_encodings
        self.positional_encoding_type = positional_encoding_type
        self.save_dir_root = save_dir
        self.save_dir = self.get_save_dir()

    def __len__(self):
        return self.len

    @abstractmethod
    def get_save_dir(self):
        pass

    def get_positional_encodings_as_tensors(self, idx):
        positional_encodings = self.load_positional_encodings(idx)
        return positional_encodings

    def get_neighborhood_matrices(self, idx):
        all_neighborhood_matrices = self.load_neighborhood_matrices(idx)
        return all_neighborhood_matrices

    def get_len_path(self):
        return os.path.join(self.save_dir, "len.pickle")

    def get_cell_complex_path(self, idx=None):
        cell_complexes_path = os.path.join(self.save_dir, "cell_complexes")
        if idx is None:
            return cell_complexes_path
        return os.path.join(cell_complexes_path, f"{idx}.pickle")

    def get_positional_encodings_path(self, idx=None):
        positional_encodings_path = os.path.join(
            self.save_dir,
            f"lifting_{self.dim_positional_encodings}"
            + f"_pe_type_{self.positional_encoding_type}",
        )
        if idx is None:
            return positional_encodings_path
        return os.path.join(positional_encodings_path, f"{idx}.pickle")

    def get_neighborhood_matrices_path(self, idx=None):
        neighborhood_matrices_path = os.path.join(
            self.save_dir, "neighborhood_matrices"
        )
        if idx is None:
            return neighborhood_matrices_path
        return os.path.join(neighborhood_matrices_path, f"{idx}.pickle")

    def save_cell_complex(self, cell_complex, idx):
        path = self.get_cell_complex_path(idx)
        create_folders_if_needed(path)
        with open(path, "wb") as f:
            pickle.dump(cell_complex, f, pickle.HIGHEST_PROTOCOL)

    def load_cell_complex(self, idx):
        with open(self.get_cell_complex_path(idx), "rb") as f:
            cell_complex = pickle.load(f)
        return cell_complex

    def load_neighborhood_matrices(self, idx):
        return torch.load(self.get_neighborhood_matrices_path(idx))

    def save_positional_encodings(self, positional_encodings, idx):
        path = self.get_positional_encodings_path(idx)
        create_folders_if_needed(path)
        torch.save(positional_encodings, path)

    def save_neighborhood_matrices(self, neighborhood_matrices, idx):
        path = self.get_neighborhood_matrices_path(idx)
        create_folders_if_needed(path)
        torch.save(neighborhood_matrices, path)

    def load_positional_encodings(self, idx):
        return torch.load(self.get_positional_encodings_path(idx))

    def save_len(self, dataset_len):
        path = self.get_len_path()
        create_folders_if_needed(path)
        with open(path, "wb") as f:
            pickle.dump(dataset_len, f, pickle.HIGHEST_PROTOCOL)

    def load_len(self):
        path = self.get_len_path()
        with open(path, "rb") as f:
            dataset_len = pickle.load(f)
        return dataset_len

    def generate_neighborhood_matrices(self):
        self.len = self.load_len()
        for idx in tqdm(range(self.len)):
            cell_complex = self.load_cell_complex(idx)
            neighborhood_matrices = get_all_neighborhood_matrices(cell_complex)
            self.save_neighborhood_matrices(neighborhood_matrices, idx)

    def generate_positional_encodings(self):
        # We need the len of the dataset, that may not be not loaded yet if the complexes already exist.
        self.len = self.load_len()
        for idx in tqdm(range(len(self))):
            cell_complex = self.load_cell_complex(idx)
            positional_encodings = get_positional_encodings(
                t_complex=cell_complex,
                pe_type=self.positional_encoding_type,
                length_positional_encodings=self.dim_positional_encodings,
            )
            self.save_positional_encodings(positional_encodings, idx)

    def generate_positional_encodings_if_needed(self):
        if not os.path.exists(self.get_positional_encodings_path()):
            print("Generating positional encodings for cell complexes.")
            self.generate_positional_encodings()
