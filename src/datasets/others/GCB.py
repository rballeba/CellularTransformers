import os
import pickle

import networkx as nx
import numpy as np
import torch
from toponetx import homology_cycle_cell_complex
from torch_geometric.data import Data
from tqdm import tqdm

from datasets.BaseDataset import DataModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData
from datasets.others.InDiskFromGraphDataset import InDiskFromGraphDataset, get_features, get_node_features, \
    get_edge_features
from datasets.others.gcb_external.torch_loader import GraphClassificationBench
from positional_encodings.PositionalEncodings import PositionalEncodingsType
from utils import create_folders_if_needed


def generate_cell_complex_from_networkx_graph(G: nx.Graph):
    cell_complex = homology_cycle_cell_complex(G)
    return cell_complex


def fill_cells_with_vertex_features(cell_complex):
    """
    Fill the cells with the vertex features. The vertex features are the signals of the nodes of the cell complex.
    Args:
        cell_complex:
    Returns: None
    """
    for cell in cell_complex.cells:
        # We simply add zero to the ring features to indicate "no features".
        cell["x"] = torch.tensor([0.], dtype=torch.float32)


def generate_graph_from_torch_graph_benchmark_example(data):
    G = nx.Graph()
    # Iterate over nodes and add them to the graph next to their features
    node_features = np.argmax(data.x, axis=1) + 1
    for i in range(data.x.shape[0]):
        G.add_node(
            i, x=np.array([node_features[i]])
        )  # Adding 1 to avoid 0 values to use 0 as indicator of no feature
    # Iterate over edges and add them to the graph
    already_added_edges = set()
    for i in range(data.edge_index.shape[1]):
        edge = (data.edge_index[0, i].item(), data.edge_index[1, i].item())
        if edge not in already_added_edges:
            # Range of attr. is from 1 to 3, so zero is not used and thus we can use it as indicator of no feature
            signal = np.concatenate(
                [G.nodes[edge[0]]["x"], G.nodes[edge[1]]["x"]]
            )
            G.add_edge(
                edge[0],
                edge[1],
                x=signal,
            )
            already_added_edges.add(edge)
    return G


class GraphClassificationBenchDataset(InDiskFromGraphDataset):
    num_classes = 3

    def __init__(
            self,
            dataset_modality: DataModality,
            small: bool,
            easy: bool,
            length_positional_encodings=8,
            save_dir_root="./data",
            positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
    ):
        self.dataset_type = f"easy_{easy}_small_{small}"
        super().__init__(
            dataset_modality,
            length_positional_encodings,
            save_dir_root,
            positional_encoding_type,
        )
        self.small, self.easy = small, easy
        self.raw_save_dir = self.get_raw_save_dir()
        self.generate_dataset_if_needed()
        self.len = self.load_len()
        self.train_idx = self.load_split("train")
        self.valid_idx = self.load_split("valid")
        self.test_idx = self.load_split("test")

    input_number_of_properties_per_feature = 5

    def __len__(self):
        return self.len

    def to_data(self, idx) -> Data:
        cell_complex = self.load_cell_complex(idx)
        x = get_node_features(cell_complex)
        edge_attr = get_edge_features(cell_complex)
        edge_tuples = [(edge[0], edge[1]) for edge in cell_complex.edges]
        edge_index = torch.tensor(edge_tuples, dtype=torch.int64).t().contiguous()
        y = torch.tensor([[self.load_label(idx)]], dtype=torch.int64)
        pe = self.get_positional_encodings_as_tensors(idx)[0]
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, pe=pe)

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for ZINC dataset"
        )

    def to_cell_complex(self, idx):
        cell_complex = self.load_cell_complex(idx)
        features = get_features(cell_complex)
        label = torch.tensor([[self.load_label(idx)]], dtype=torch.int64)
        other_features = dict()
        neighborhood_matrices = self.get_neighborhood_matrices(idx)
        positional_encodings = self.get_positional_encodings_as_tensors(idx)
        other_features["positional_encodings"] = positional_encodings
        other_features["y"] = label
        return CellComplexData(
            signals=features,
            neighborhood_matrices=neighborhood_matrices,
            other_features=other_features,
        )

    @property
    def label_length(self):
        return self.num_classes

    @property
    def features_length(self) -> dict[int, int]:
        return {
            0: 1,
            1: 1,
            2: 1
        }

    @property
    def train_indices(self):
        return self.train_idx

    @property
    def test_indices(self):
        return self.test_idx

    @property
    def valid_indices(self):
        return self.valid_idx

    def get_save_dir(self):
        gcb_folder = f"graph_classification_bench_{self.dataset_type}"
        return os.path.join(self.save_dir_root, gcb_folder)

    def get_raw_save_dir(self):
        gcb_folder = f"graph_classification_bench_{self.dataset_type}_raw"
        return os.path.join(self.save_dir_root, gcb_folder)

    def get_split_path(self, split_type):
        assert split_type in ["train", "valid", "test"]
        return os.path.join(self.save_dir, f"{split_type}_split.npy")

    def get_cell_complex_path(self, idx=None):
        cell_complexes_path = os.path.join(self.save_dir, "cell_complexes")
        if idx is None:
            return cell_complexes_path
        return os.path.join(cell_complexes_path, f"{idx}.pickle")

    def get_labels_path(self, idx=None):
        labels_path = os.path.join(self.save_dir, "labels")
        if idx is None:
            return labels_path
        return os.path.join(labels_path, f"{idx}.npy")

    def save_split(self, split, split_type):
        assert split_type in ["train", "valid", "test"]
        split_path = self.get_split_path(split_type)
        np.save(split_path, split)

    def load_split(self, split_type):
        assert split_type in ["train", "valid", "test"]
        path = self.get_split_path(split_type)
        split = torch.from_numpy(np.load(path).astype(np.int64))
        return split

    def save_label(self, label, idx):
        path = self.get_labels_path(idx)
        create_folders_if_needed(path)
        with open(path, "wb") as f:
            pickle.dump(label, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_label(self, idx):
        with open(self.get_labels_path(idx), "rb") as f:
            label = pickle.load(f)
        return label

    def generate_common_dataset_if_needed(self):
        if not self.common_dataset_exists():
            print("Loading Graph Classification Bench dataset")
            train_dataset = GraphClassificationBench(
                self.raw_save_dir, split="train", easy=self.easy, small=self.small
            )
            val_dataset = GraphClassificationBench(
                self.raw_save_dir, split="val", easy=self.easy, small=self.small
            )
            test_dataset = GraphClassificationBench(
                self.raw_save_dir, split="test", easy=self.easy, small=self.small
            )
            train_len, val_len, test_len = (
                len(train_dataset),
                len(val_dataset),
                len(test_dataset),
            )
            self.len = train_len + val_len + test_len
            self.save_len(self.len)
            print("Generating cell complexes from graphs by adding cycles")
            self.generate_cell_complexes(train_dataset, val_dataset, test_dataset)
            print("Generating neighborhood matrices")
            self.generate_neighborhood_matrices()
            print("Generating labels")
            self.generate_labels(train_dataset, val_dataset, test_dataset)
            print("Generating splits")
            self.generate_splits(train_len, val_len, test_len)

    def common_dataset_exists(self):
        return (
                os.path.exists(self.get_cell_complex_path())
                and os.path.exists(self.get_labels_path())
                and os.path.exists(self.get_len_path())
                and os.path.exists(self.get_split_path("train"))
                and os.path.exists(self.get_split_path("valid"))
                and os.path.exists(self.get_split_path("test"))
        )

    def generate_cell_complexes(self, train_dataset, val_dataset, test_dataset):
        idx = 0
        # Custom tqdm with idx
        with tqdm(
                total=len(train_dataset) + len(val_dataset) + len(test_dataset)
        ) as pbar:
            for dataset in [train_dataset, val_dataset, test_dataset]:
                for data in dataset:
                    self.generate_and_save_cell_complex_and_features_for_original_example(
                        data, idx
                    )
                    idx += 1
                    pbar.update(1)

    def generate_labels(self, train_dataset, val_dataset, test_dataset):
        idx = 0
        with tqdm(
                total=len(train_dataset) + len(val_dataset) + len(test_dataset)
        ) as pbar:
            for dataset in [train_dataset, val_dataset, test_dataset]:
                for data in dataset:
                    self.save_label(data.y.item(), idx)
                    idx += 1
                    pbar.update(1)

    def generate_and_save_cell_complex_and_features_for_original_example(
            self, data, idx
    ):
        graph = generate_graph_from_torch_graph_benchmark_example(data)
        cell_complex = generate_cell_complex_from_networkx_graph(graph)
        fill_cells_with_vertex_features(cell_complex)
        self.save_cell_complex(cell_complex, idx)

    def generate_splits(self, train_len, val_len, test_len):
        train_split = np.arange(0, train_len)
        val_split = np.arange(train_len, train_len + val_len)
        test_split = np.arange(train_len + val_len, train_len + val_len + test_len)
        self.save_split(train_split, "train")
        self.save_split(val_split, "valid")
        self.save_split(test_split, "test")

    def generate_dataset_if_needed(self):
        self.generate_common_dataset_if_needed()
        self.generate_positional_encodings_if_needed()
