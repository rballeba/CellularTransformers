import gzip
import os
from functools import partial
from typing import Optional

import pandas as pd
import torch
from jaxtyping import Int
from ogb.graphproppred import GraphPropPredDataset
from pandas import Series
from rdkit.Chem.rdchem import BondType as BT
from torch_geometric.data import Data
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.cellular_data.Neighborhoods import get_all_neighborhood_matrices
from datasets.molecules.Mol2Cell import mol2cell, mol2cell_length, extract_molecule_signals
from datasets.molecules.Smiles2Cell import (
    smiles2cell,
    smiles2cell_length,
)
from positional_encodings.PositionalEncodings import (
    PositionalEncodingsType,
    get_positional_encodings,
)


class Molhiv(BaseDataset):
    """
    Molhiv is a molecule dataset from OGB. Objective: predict whether a molecule inhibits HIV virus replication or not.
    """

    total_examples = 41127.
    positive_samples = 1443.
    negative_samples = 39684.

    def __init__(
            self,
            dataset_modality: DataModality,
            length_positional_encodings: int = 8,
            save_dir_root: str = "./data",
            positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
            force_reload: bool = False,
            n_jobs: int = 16,
    ):
        super().__init__(
            task_modality=TaskModality.WHOLE_INPUT_BINARY_CLASSIFICATION,
            dataset_modality=dataset_modality,
        )
        self.force_reload = force_reload
        self.save_dir_root = save_dir_root
        self.length_positional_encodings = length_positional_encodings
        self.positional_encoding_type = positional_encoding_type
        self.n_jobs = n_jobs
        # Parameters that will be filled while processing the dataset
        (self.length, self._train_indices, self._val_indices, self._test_indices) = (
            None,
            None,
            None,
            None,
        )
        # Process the dataset
        self.process()

    def __len__(self):
        if self.length is None:
            self.length = int(torch.load(self.length_file))
        return self.length

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for Molhiv dataset"
        )

    def to_cell_complex(self, index) -> CellComplexData:
        # Load data
        cell_complex = torch.load(self.molecules_path(index))
        neighborhood_matrices = torch.load(self.neighborhood_matrices_path(index))
        pe = torch.load(self.positional_encodings_path(index))
        signals = extract_molecule_signals(cell_complex)
        # Set data
        other_features = dict()
        other_features["positional_encodings"] = pe
        other_features["y"] = cell_complex.y
        return CellComplexData(
            signals=signals,
            neighborhood_matrices=neighborhood_matrices,
            other_features=other_features,
        )

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for Molhiv dataset"
        )

    @property
    def features_length(self) -> dict[int, int]:
        return mol2cell_length()

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        if self._train_indices is None:
            self._train_indices = torch.load(self.split_path("train"))
        return self._train_indices

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        if self._test_indices is None:
            self._test_indices = torch.load(self.split_path("test"))
        return self._test_indices

    @property
    def valid_indices(
            self,
    ) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        if self._val_indices is None:
            self._val_indices = torch.load(self.split_path("valid"))
        return self._val_indices

    @property
    def raw_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "molhiv_raw")

    @property
    def processed_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "molhiv_cell")

    @property
    def length_file(self) -> str:
        return os.path.join(self.processed_save_dir, "length.pt")

    atoms_in_dataset = [
        "Zr",
        "Pd",
        "Ho",
        "Rh",
        "B",
        "Ga",
        "Fe",
        "V",
        "Hg",
        "Mo",
        "Sn",
        "Mg",
        "Zn",
        "F",
        "Gd",
        "O",
        "Br",
        "Na",
        "K",
        "Ca",
        "U",
        "Ir",
        "Sb",
        "Pt",
        "As",
        "Se",
        "Ni",
        "Si",
        "Ac",
        "Pb",
        "Li",
        "Au",
        "S",
        "Te",
        "W",
        "Al",
        "Co",
        "Bi",
        "Ge",
        "Cr",
        "Ru",
        "Tl",
        "H",
        "P",
        "Ag",
        "Mn",
        "Cs",
        "Re",
        "Ti",
        "C",
        "I",
        "N",
        "Tb",
        "Cl",
        "Cu",
    ]

    bond_types_in_dataset = [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC, BT.DATIVE]

    def molecules_path(self, idx: Optional[int] = None) -> str:
        base_path = os.path.join(self.processed_save_dir, "molecules")
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def neighborhood_matrices_path(self, idx: Optional[int] = None) -> str:
        base_path = os.path.join(self.processed_save_dir, "neighborhood_matrices")
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def split_path(self, mode: Optional[str] = None) -> str:
        base_path = os.path.join(self.processed_save_dir, "splits")
        if mode is not None:
            assert mode in ["train", "valid", "test"]
            base_path = os.path.join(base_path, f"{mode}.pt")
        return base_path

    @property
    def molecules_are_generated(self) -> bool:
        return (
                os.path.exists(self.molecules_path())
                and os.path.exists(self.length_file)
                and os.path.exists(self.neighborhood_matrices_path())
                and os.path.exists(self.split_path())
        )

    def process_single_molecule(self, idx, df) -> None:
        molecule_molhiv = df.iloc[idx]
        smiles = molecule_molhiv["smiles"]
        y = torch.tensor(molecule_molhiv["HIV_active"], dtype=torch.float32)
        # Generate and save molecule cell complexes
        cell_complex = mol2cell(
            smiles,
        )
        """
        cell_complex = smiles2cell(
            smiles,
            use_positions=False,
            atoms_in_dataset=self.atoms_in_dataset,
            bonds_in_dataset=self.bond_types_in_dataset,
        )
        """
        cell_complex.y = y
        torch.save(cell_complex, self.molecules_path(molecule_molhiv.name))
        # Generate and save neighborhood matrices
        neighborhood_matrices = get_all_neighborhood_matrices(cell_complex)
        torch.save(neighborhood_matrices, self.neighborhood_matrices_path(idx))

    def generate_and_save_molecules(self) -> None:
        print("Downloading raw Molhiv dataset...")
        graph_dataset = GraphPropPredDataset(name="ogbg-molhiv", root=self.raw_save_dir)
        print("Processing smiles...")
        # First, we open the smiles + labels compressed in the mappings downloaded folder. It is a CSV, so we use
        # pandas.
        mapping_folder = os.path.join(self.raw_save_dir, "ogbg_molhiv", "mapping")
        mapping_gz_file = os.path.join(mapping_folder, "mol.csv.gz")
        with gzip.open(mapping_gz_file, "rb") as f:
            # Read the file
            mapping = pd.read_csv(f)
        os.makedirs(self.processed_save_dir, exist_ok=True)
        # Create folders were the data will be saved.
        os.makedirs(self.molecules_path(), exist_ok=True)  # Create molecules folder.
        os.makedirs(
            self.neighborhood_matrices_path(), exist_ok=True
        )  # Create neighborhood matrices.
        os.makedirs(self.split_path(), exist_ok=True)
        # Save the length of the dataset
        torch.save(len(graph_dataset), self.length_file)
        # Now we iterate over the dataset and save the smiles and labels.
        _ = process_map(
            partial(self.process_single_molecule, df=mapping),
            range(len(mapping)),
            max_workers=self.n_jobs,
            desc="Processing molecules",
            chunksize=16,
        )
        """
        for idx, row in tqdm(mapping.iterrows(), total=mapping.shape[0]):
            self.process_single_molecule(idx, row)
        """
        # Now generate the splits.
        print("Generating splits...")
        split_idx = graph_dataset.get_idx_split()  # Get the split indices
        train_idx = torch.tensor(split_idx["train"])  # Get the train indices
        valid_idx = torch.tensor(split_idx["valid"])  # Get the validation indices
        test_idx = torch.tensor(split_idx["test"])  # Get the test indices
        # Finally, save splits
        torch.save(train_idx, self.split_path("train"))
        torch.save(valid_idx, self.split_path("valid"))
        torch.save(test_idx, self.split_path("test"))

    @property
    def label_length(self) -> int:
        return 1

    def positional_encodings_path(self, idx: Optional[int] = None) -> str:
        pe_folder_name = f"{self.positional_encoding_type.value}_length_{self.length_positional_encodings}"
        base_path = os.path.join(
            self.processed_save_dir, "positional_encodings", pe_folder_name
        )
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def generate_and_save_positional_encodings(self) -> None:
        print("Generating positional encodings for the dataset...")
        os.makedirs(self.positional_encodings_path(), exist_ok=True)  # Create pe type.
        for i in tqdm(range(len(self))):
            # Process each molecule on the dataset
            cell_complex = torch.load(self.molecules_path(i))
            positional_encodings = get_positional_encodings(
                t_complex=cell_complex,
                pe_type=self.positional_encoding_type,
                length_positional_encodings=self.length_positional_encodings,
            )
            torch.save(positional_encodings, self.positional_encodings_path(i))

    @property
    def positional_encodings_are_generated(self) -> bool:
        return os.path.exists(self.positional_encodings_path())

    def process(self):
        if not self.molecules_are_generated or self.force_reload:
            self.generate_and_save_molecules()
        # Most important thing is the length of the dataset. If the molecules have been already generated,
        # we can safely load the length
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_and_save_positional_encodings()
