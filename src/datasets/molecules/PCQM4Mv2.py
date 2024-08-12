import os
from typing import Optional

import torch
from jaxtyping import Int
from ogb.lsc import PCQM4Mv2Dataset
from torch_geometric.data import Data
from tqdm import tqdm

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.cellular_data.Neighborhoods import get_all_neighborhood_matrices
from datasets.molecules.Smiles2Cell import smiles2cell, smiles2cell_length
from datasets.positional_encodings.PositionalEncodings import PositionalEncodingsType


class PCQM4Mv2(BaseDataset):
    """PCQM4Mv2 is a large-scale molecule dataset from OGB. Objective: predicting DFT-calculated HOMO-LUMO energy gap
    of molecules."""

    def __init__(self, dataset_modality: DataModality,
                 dim_positional_encodings: int = 8,
                 save_dir_root: str = "./data",
                 positional_encoding_type: PositionalEncodingsType =
                 PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 force_reload: bool = False
                 ):
        super().__init__(task_modality=TaskModality.WHOLE_INPUT_REGRESSION,
                         dataset_modality=dataset_modality)
        self.force_reload = force_reload
        self.save_dir_root = save_dir_root
        self.dim_positional_encodings = dim_positional_encodings
        self.positional_encoding_type = positional_encoding_type
        self.force_reload = force_reload
        # Parameters that will be filled while processing the dataset
        (self.length, self._train_indices,
         self._val_indices, self._test_indices) = None, None, None, None
        # Process the dataset
        self.process()

    def __len__(self):
        if self.length is None:
            self.length = int(torch.load(self.length_file))
        return self.length

    @property
    def molecules_are_generated(self) -> bool:
        # TODO Completar método
        return True

    @property
    def positional_encodings_are_generated(self) -> bool:
        # TODO: Completar método
        return True

    @property
    def splits_are_generated(self) -> bool:
        # TODO: Completar método
        return True

    @property
    def raw_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, 'pcqm4mv2_raw')

    @property
    def processed_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "pcqm4mv2_cell")

    @property
    def length_file(self) -> str:
        return os.path.join(self.processed_save_dir, "length.pt")

    def molecules_path(self, idx: Optional[int]) -> str:
        base_path = os.path.join(self.raw_save_dir, "molecules")
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def neighborhood_matrices_path(self, idx: Optional[int]) -> str:
        base_path = os.path.join(self.processed_save_dir, "neighborhood_matrices")
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def positional_encodings_path(self, idx: Optional[int]) -> str:
        base_path = os.path.join(self.processed_save_dir, "positional_encodings")
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def generate_and_save_molecules(self) -> None:
        print("Loading raw PCQM4Mv2 dataset...")
        smiles_ds = PCQM4Mv2Dataset(root=self.raw_save_dir, only_smiles=True)
        print("Raw PCQM4Mv2 loaded. Generating cell complex dataset...")
        # Save the length of the dataset
        torch.save(len(smiles_ds), self.length_file)
        # Process all the smiles and generate cellular_data complexes from it.
        for i in tqdm(range(len(smiles_ds))):
            smiles, y = smiles_ds[i]
            # Generate and save molecule cell complexes
            molecule_cell_cmplx = smiles2cell(smiles)
            # Add labels to the cell complex
            molecule_cell_cmplx.y = torch.tensor(y, dtype=torch.float32)
            torch.save(molecule_cell_cmplx, self.molecules_path(i))
            # Generate and save neighborhood matrices
            neighborhood_matrices = get_all_neighborhood_matrices(molecule_cell_cmplx)
            torch.save(neighborhood_matrices, self.neighborhood_matrices_path(i))
        print("PCQM4Mv2 cell dataset generated.")

    def generate_and_save_positional_encodings(self) -> None:
        print("Generating positional encodings for the dataset...")
        for i in tqdm(range(len(self))):
            cell_complex = torch.load(self.molecules_path(i))
            positional_encodings = self.generate_positional_encodings(cell_complex)
            torch.save(positional_encodings, self.positional_encodings_path(i))

    def generate_and_save_splits(self) -> None:
        # TODO: Save in disk
        pass

    @property
    def features_length(self) -> dict[int, int]:
        return smiles2cell_length()

    def process(self) -> None:
        if not self.molecules_are_generated or self.force_reload:
            self.generate_and_save_molecules()
        # Most important thing is the length of the dataset. If the molecules have been already generated,
        # we can safely load the length
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_and_save_positional_encodings()
        if not self.splits_are_generated or self.force_reload:
            self.generate_and_save_splits()

    def to_data(self, index) -> Data:
        pass

    def to_cell_complex(self, index) -> CellComplexData:
        pass

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        pass

    @property
    def label_length(self) -> int:
        return 1

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        pass

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        pass

    @property
    def valid_indices(self) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        pass

    def generate_positional_encodings(self, cell_complex):
        pass
