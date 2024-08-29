import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import Optional

import torch
from jaxtyping import Int, Float
from ogb.lsc import PCQM4Mv2Dataset
from rdkit.Chem import BondType
from rdkit.Chem.rdchem import BondType as BT
from torch_geometric.data import Data
from tqdm import tqdm

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.cellular_data.Neighborhoods import get_all_neighborhood_matrices
from datasets.molecules.Smiles2Cell import (
    smiles2cell,
    smiles2cell_length,
    extract_molecule_signals,
)
from positional_encodings.PositionalEncodings import (
    PositionalEncodingsType,
    get_positional_encodings,
)


class PCQM4Mv2(BaseDataset):
    """PCQM4Mv2 is a large-scale molecule dataset from OGB. Objective: predicting DFT-calculated HOMO-LUMO energy gap
    of molecules."""

    def __init__(
        self,
        dataset_modality: DataModality,
        length_positional_encodings: int = 8,
        save_dir_root: str = "./data",
        positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
        force_reload: bool = False,
    ):
        super().__init__(
            task_modality=TaskModality.WHOLE_INPUT_REGRESSION,
            dataset_modality=dataset_modality,
        )
        self.force_reload = force_reload
        self.save_dir_root = save_dir_root
        self.length_positional_encodings = length_positional_encodings
        self.positional_encoding_type = positional_encoding_type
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

    @property
    def molecules_are_generated(self) -> bool:
        return (
            os.path.exists(self.molecules_path())
            and os.path.exists(self.length_file)
            and os.path.exists(self.neighborhood_matrices_path())
            and os.path.exists(self.split_path())
        )

    @property
    def positional_encodings_are_generated(self) -> bool:
        return os.path.exists(self.positional_encodings_path())

    @property
    def raw_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "pcqm4mv2_raw")

    @property
    def processed_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "pcqm4mv2_cell")

    @property
    def length_file(self) -> str:
        return os.path.join(self.processed_save_dir, "length.pt")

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
            assert mode in ["train", "valid", "test-dev", "test-challenge"]
            base_path = os.path.join(base_path, f"{mode}.pt")
        return base_path

    def positional_encodings_path(self, idx: Optional[int] = None) -> str:
        pe_folder_name = f"{self.positional_encoding_type.value}_length_{self.length_positional_encodings}"
        base_path = os.path.join(
            self.processed_save_dir, "positional_encodings", pe_folder_name
        )
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    def process_single_molecule(
        self, args: tuple[int, str, Float[torch.Tensor, "..."]]
    ) -> None:
        i, smiles, y = args
        # Generate and save molecule cell complexes
        molecule_cell_cmplx = smiles2cell(
            smiles,
            use_positions=False,
            atoms_in_dataset=self.atoms_in_dataset,
            bonds_in_dataset=self.bond_types_in_dataset,
        )
        # Add labels to the cell complex
        molecule_cell_cmplx.y = torch.tensor(y, dtype=torch.float32)
        torch.save(molecule_cell_cmplx, self.molecules_path(i))
        # Generate and save neighborhood matrices
        neighborhood_matrices = get_all_neighborhood_matrices(molecule_cell_cmplx)
        torch.save(neighborhood_matrices, self.neighborhood_matrices_path(i))

    def generate_and_save_molecules(self, max_workers: int = 8) -> None:
        print("Loading raw PCQM4Mv2 dataset...")
        smiles_ds = PCQM4Mv2Dataset(root=self.raw_save_dir, only_smiles=True)
        print("Raw PCQM4Mv2 loaded. Generating cell complex dataset...")
        os.makedirs(self.processed_save_dir, exist_ok=True)
        # Create folders were the data will be saved.
        os.makedirs(self.molecules_path(), exist_ok=True)  # Create molecules folder.
        os.makedirs(
            self.neighborhood_matrices_path(), exist_ok=True
        )  # Create neighborhood matrices.
        # Save the length of the dataset
        torch.save(len(smiles_ds), self.length_file)
        # Process all the smiles and generate cellular_data complexes from it.
        # Prepare arguments for parallel processing.
        max_workers = min(
            max_workers, cpu_count()
        )  # Number of workers used during preprocessing.
        print("Preparing smiles for parallel processing...")
        args_list = [(i, *smiles_ds[i]) for i in range(len(smiles_ds))]
        # Use ProcessPoolExecutor for parallel processing
        print("Processing smiles...")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(self.process_single_molecule, arg) for arg in args_list
            ]
            try:
                for _ in tqdm(as_completed(futures), total=len(futures)):
                    pass  # This will update the progress bar as tasks complete
            except Exception as e:
                print(f"Exception occurred: {e}")
                print(f"Trying to shut down the executor...")
                executor.shutdown(wait=False)
                print(f"Executor shut down.")
                raise e
        # Finally, save splits
        self.generate_and_save_splits(smiles_ds)
        print("PCQM4Mv2 cell dataset generated.")

    def process_single_positional_encoding(self, i: int) -> None:
        cell_complex = torch.load(self.molecules_path(i))
        positional_encodings = get_positional_encodings(
            t_complex=cell_complex,
            pe_type=self.positional_encoding_type,
            length_positional_encodings=self.length_positional_encodings,
        )
        torch.save(positional_encodings, self.positional_encodings_path(i))

    def generate_and_save_positional_encodings(self, max_workers: int = 8) -> None:
        print("Generating positional encodings for the dataset...")
        os.makedirs(self.positional_encodings_path(), exist_ok=True)  # Create pe type.
        # Prepare arguments for parallel processing.
        max_workers = min(
            max_workers, cpu_count()
        )  # Number of workers used during preprocessing.
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(self.process_single_positional_encoding, arg)
                for arg in range(len(self))
            ]
            for _ in tqdm(as_completed(futures), total=len(futures)):
                pass  # This will update the progress bar as tasks complete

    def generate_and_save_splits(self, smiles_ds) -> None:
        os.makedirs(self.split_path(), exist_ok=True)
        split_dict = smiles_ds.get_idx_split()
        train_idx = split_dict[
            "train"
        ]  # numpy array storing indices of training molecules
        valid_idx = split_dict[
            "valid"
        ]  # numpy array storing indices of validation molecules
        testdev_idx = split_dict[
            "test-dev"
        ]  # numpy array storing indices of test-dev molecules
        testchallenge_idx = split_dict[
            "test-challenge"
        ]  # numpy array storing indices of test-challenge molecules
        torch.save(torch.tensor(train_idx), self.split_path("train"))
        torch.save(torch.tensor(valid_idx), self.split_path("valid"))
        torch.save(torch.tensor(testdev_idx), self.split_path("test-dev"))
        torch.save(torch.tensor(testchallenge_idx), self.split_path("test-challenge"))

    @property
    def features_length(self) -> dict[int, int]:
        return smiles2cell_length(self.atoms_in_dataset, self.bond_types_in_dataset)

    @property
    def atoms_in_dataset(self) -> list[str]:
        return [
            "Zn",
            "V",
            "S",
            "P",
            "Se",
            "Sc",
            "N",
            "H",
            "He",
            "Ge",
            "Be",
            "O",
            "Mg",
            "Si",
            "Ni",
            "Ti",
            "Ne",
            "C",
            "Li",
            "Ca",
            "F",
            "Al",
            "Ar",
            "B",
            "Cl",
            "Na",
            "Kr",
            "Ga",
            "Fe",
            "As",
            "Cu",
            "Br",
        ]

    @property
    def bond_types_in_dataset(self) -> list[BondType]:
        return [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC]

    def process(self) -> None:
        if not self.molecules_are_generated or self.force_reload:
            self.generate_and_save_molecules()
        # Most important thing is the length of the dataset. If the molecules have been already generated,
        # we can safely load the length
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_and_save_positional_encodings()

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for PCQM4Mv2 dataset"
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
            "Simplicial complex format has not been implemented yet for PCQM4Mv2 dataset"
        )

    @property
    def label_length(self) -> int:
        return 1

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        if self._train_indices is None:
            self._train_indices = torch.load(self.split_path("train"))
        return self._train_indices

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        if self._test_indices is None:
            self._test_indices = torch.load(self.split_path("test-dev"))
        return self._test_indices

    @property
    def valid_indices(
        self,
    ) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        if self._val_indices is None:
            self._val_indices = torch.load(self.split_path("valid"))
        return self._val_indices
