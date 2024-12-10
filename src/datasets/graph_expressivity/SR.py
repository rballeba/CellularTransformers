import os.path
from typing import Optional

import networkx as nx
import toponetx as tnx
import torch
from jaxtyping import Int
from toponetx import CellComplex
from torch_geometric.data import Data
from tqdm import tqdm

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.cellular_data.Neighborhoods import get_all_neighborhood_matrices
from datasets.molecules.Smiles2Cell import extract_molecule_signals as extract_complex_signals
from positional_encodings.PositionalEncodings import PositionalEncodingsType, get_positional_encodings

sr_available_families = {'sr281264',
                         'sr251256',
                         'sr401224',
                         'sr291467',
                         'sr351899',
                         'sr351668',
                         'sr16622',
                         'sr361446',
                         'sr261034'}


def _lift_graph(graph: nx.Graph) -> CellComplex:
    cell_complex = tnx.CellComplex()
    for node in graph.nodes:
        cell_complex.add_node(node, x=torch.tensor([1.0]))
    for edge in graph.edges:
        cell_complex.add_edge(edge[0], edge[1], x=torch.tensor([2.0]))
    for cycle in nx.cycle_basis(graph):
        cell_complex.add_cell(cell=cycle, rank=2, x=torch.tensor([len(cycle)]))
    return cell_complex


class SR(BaseDataset):
    def __init__(self,
                 family: str,
                 dataset_modality: DataModality,
                 length_positional_encodings: int = 8,
                 data_root: str = './datasets/graph_expressivity/raw/',
                 save_dir_root: str = "./data",
                 positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 force_reload: bool = False):
        super().__init__(
            task_modality=TaskModality.WHOLE_INPUT_REGRESSION,
            dataset_modality=dataset_modality,
        )
        assert family in sr_available_families, \
            f"Family {family} not available. Available families: {sr_available_families}"
        self.data_root = data_root
        self.family = family
        self.force_reload = force_reload
        self.save_dir_root = save_dir_root
        self.length_positional_encodings = length_positional_encodings
        self.positional_encoding_type = positional_encoding_type
        # Available when loaded
        self._complexes, self._neighborhood_matrices, self._pe = None, None, None
        self.process()

    def __len__(self) -> int:
        return len(self._complexes)

    @property
    def family_file(self):
        return os.path.join(self.data_root, f'{self.family}.g6')

    @property
    def complexes_path(self):
        return os.path.join(self.save_dir, f'{self.family}_complexes.pt')

    @property
    def neighborhood_matrices_path(self):
        return os.path.join(self.save_dir, f'{self.family}_neighborhood_matrices.pt')

    @property
    def positional_encodings_path(self) -> str:
        pe_filename = f"{self.family}_{self.positional_encoding_type.value}_length_{self.length_positional_encodings}.pt"
        return os.path.join(self.save_dir, pe_filename)

    @property
    def positional_encodings_are_generated(self) -> bool:
        return os.path.exists(self.positional_encodings_path)

    @property
    def save_dir(self):
        return os.path.join(self.save_dir_root, 'SR')

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for SR dataset"
        )

    def to_cell_complex(self, index) -> CellComplexData:
        cell_complex = self._complexes[index]
        neighborhood_matrices = self._neighborhood_matrices[index]
        pe = self._pe[index]
        signals = extract_complex_signals(cell_complex)
        # Set data
        other_features = dict()
        other_features["positional_encodings"] = pe
        return CellComplexData(
            signals=signals,
            neighborhood_matrices=neighborhood_matrices,
            other_features=other_features,
        )

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for SR dataset"
        )

    @property
    def label_length(self) -> int:
        return 0

    @property
    def features_length(self) -> dict[int, int]:
        return {0: 1, 1: 1, 2: 1}

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        return torch.arange(len(self))

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        return self.train_indices

    @property
    def valid_indices(self) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        return self.train_indices

    @property
    def complexes_are_generated(self) -> bool:
        return (os.path.exists(self.complexes_path)
                and os.path.exists(self.neighborhood_matrices_path))

    def generate_and_save_complexes(self) -> None:
        print("Generating SR complexes...")
        os.makedirs(self.save_dir, exist_ok=True)
        # First, we load the family of graphs
        graphs = nx.read_graph6(self.family_file)
        # Then, we generate the complexes
        complexes = [_lift_graph(graph) for graph in tqdm(graphs)]
        # Now, we generate the neighborhood matrices
        print("Generating neighborhood matrices...")
        neighborhood_matrices = [get_all_neighborhood_matrices(cell_complex) for cell_complex in tqdm(complexes)]
        print("Saving complexes and neighborhood matrices...")
        # Now we save the complexes
        torch.save(complexes, self.complexes_path)
        # Now we save the neighborhood matrices
        torch.save(neighborhood_matrices, self.neighborhood_matrices_path)

    def generate_positional_encodings(self) -> None:
        print("Generating positional encodings for the dataset...")
        pes = []
        for idx in tqdm(range(len(self))):
            cell_complex = self._complexes[idx]
            pe = get_positional_encodings(
                t_complex=cell_complex,
                pe_type=self.positional_encoding_type,
                length_positional_encodings=self.length_positional_encodings,
            )
            pes.append(pe)
        torch.save(pes, self.positional_encodings_path)

    def load_complexes(self):
        self._complexes = torch.load(self.complexes_path)
        self._neighborhood_matrices = torch.load(self.neighborhood_matrices_path)

    def load_positional_encodings(self) -> None:
        self._pe = torch.load(self.positional_encodings_path)

    def process(self):
        if not self.complexes_are_generated or self.force_reload:
            self.generate_and_save_complexes()
        print("Loading SR complexes...")
        self.load_complexes()
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_positional_encodings()
        print("Loading positional encodings...")
        self.load_positional_encodings()

    def set_transform(self, transform):
        raise NotImplementedError(
            "Transforms have not been implemented yet for SR dataset"
        )
