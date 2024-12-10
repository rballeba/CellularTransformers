import os
import pickle
import zipfile
from typing import Optional, Literal

import pandas as pd
import torch
from jaxtyping import Int
from rdkit.Chem import BondType
from rdkit.Chem.rdchem import BondType as BT
from toponetx import CellComplex
from torch.utils.data import Dataset
from torch_geometric.data import Data, download_url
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


def combine_logP_SA_cycle_normalized_and_smiles(smiles: list[str], zinc_subdataset: Dataset,
                                                indices_to_pick: list[int]) -> pd.DataFrame:
    # Predefine the columns with empty lists
    df = pd.DataFrame(columns=['smile', 'logP_SA_cycle_normalized'])

    for idx in indices_to_pick:
        smile = smiles[idx]
        logP_SA_cycle_normalized = zinc_subdataset[idx]['logP_SA_cycle_normalized']
        next_index = len(df)
        df.loc[next_index] = [smile, logP_SA_cycle_normalized]

    return df


class ZINC(BaseDataset):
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
        self._length = 12000  # Fixed for the ZINC dataset split given in the paper "Benchmarking Graph Neural Networks"
        # https://arxiv.org/abs/2003.00982
        self._molecules, self._neighborhood_matrices, self._pe = None, None, None
        self._train_indices, self._val_indices, self._test_indices = None, None, None
        self.process()

    def __len__(self) -> int:
        return self._length

    def process_batch_molecules(
            self, chunk_raw_dataset: pd.DataFrame
    ) -> list[CellComplex]:
        molecules, neighborhood_matrices = [], []
        for idx, row in tqdm(
                chunk_raw_dataset.iterrows(), total=chunk_raw_dataset.shape[0]
        ):
            # print row
            smiles = row[0]
            cell_complex = smiles2cell(
                smiles,
                use_positions=False,
                atoms_in_dataset=self.atoms_in_dataset,
                bonds_in_dataset=self.bond_types_in_dataset,
            )
            cell_complex.logP_SA_cycle_normalized = row[1].to(torch.float32).clone().detach()
            # Generate matrices
            neighborhood_matrices_instance = get_all_neighborhood_matrices(cell_complex)
            molecules.append(cell_complex)
            neighborhood_matrices.append(neighborhood_matrices_instance)
        return molecules, neighborhood_matrices

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for ZINC dataset"
        )

    def to_cell_complex(self, index) -> CellComplexData:
        cell_complex = self._molecules[index]
        neighborhood_matrices = self._neighborhood_matrices[index]
        pe = self._pe[index]
        signals = extract_molecule_signals(cell_complex)
        # Set data
        other_features = dict()
        other_features["positional_encodings"] = pe
        other_features["y"] = cell_complex.logP_SA_cycle_normalized
        return CellComplexData(
            signals=signals,
            neighborhood_matrices=neighborhood_matrices,
            other_features=other_features,
        )

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for ZINC dataset"
        )

    atoms_in_dataset = ["H", "Br", "C", "Cl", "F", "I", "N", "O", "P", "S"]

    bond_types_in_dataset = [BT.SINGLE, BT.DOUBLE, BT.TRIPLE, BT.AROMATIC]

    @property
    def label_length(self) -> int:
        return 1

    @property
    def features_length(self) -> dict[int, int]:
        return smiles2cell_length(self.atoms_in_dataset, self.bond_types_in_dataset)

    @property
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        return self._train_indices

    @property
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        return self._test_indices

    @property
    def valid_indices(
            self,
    ) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        return self._val_indices

    @property
    def raw_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "zinc_raw")

    @property
    def processed_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "zinc_cell")

    def split_path(self, mode: Optional[str] = None) -> str:
        base_path = os.path.join(self.processed_save_dir, "splits")
        if mode is not None:
            assert mode in ["train", "val", "test"]
            base_path = os.path.join(base_path, f"{mode}.pt")
        return base_path

    @staticmethod
    def get_split_url(split: Literal["train", "val", "test"]) -> str:
        assert split in ["train", "val", "test"]
        return (
            f"https://raw.githubusercontent.com/graphdeeplearning/"
            f"benchmarking-gnns/master/data/molecules/{split}.index"
        )

    def is_raw_data_downloaded(self) -> bool:
        files_to_download = [
            "train.index",
            "val.index",
            "test.index",
            "smiles_train.txt",
            "smiles_val.txt",
            "smiles_test.txt",
            "molecules_zinc_full.zip",
        ]
        files_to_download = [
            os.path.join(self.raw_save_dir, file) for file in files_to_download
        ]
        return all([os.path.exists(file) for file in files_to_download])

    def download_raw_data(self) -> None:
        for split in ["train", "val", "test"]:
            url_end = split if split != "val" else "valid"
            download_url(
                f"https://raw.githubusercontent.com/wengong-jin/icml18-jtnn/master/data/zinc/{url_end}.txt",
                self.raw_save_dir,
                filename=f"smiles_{split}.txt",
            )
        download_url('https://www.dropbox.com/s/grhitgnuuixoxwl/molecules_zinc_full.zip?dl=1',
                     self.raw_save_dir)
        # Extract the zip file
        with zipfile.ZipFile(os.path.join(self.raw_save_dir, "molecules_zinc_full.zip"), 'r') as zip_ref:
            zip_ref.extractall(self.raw_save_dir)
        for split in ["train", "val", "test"]:
            download_url(self.get_split_url(split), self.raw_save_dir)

    @property
    def molecules_path(self) -> str:
        return os.path.join(self.processed_save_dir, "molecules_full.pt")

    @property
    def neighborhood_matrices_path(self) -> str:
        return os.path.join(self.processed_save_dir, "neighborhood_matrices.pt")

    @property
    def molecules_are_generated(self) -> bool:
        return (
                os.path.exists(self.molecules_path)
                and os.path.exists(self.neighborhood_matrices_path)
                and os.path.exists(self.split_path())
        )

    @property
    def positional_encodings_path(self) -> str:
        pe_filename = f"{self.positional_encoding_type.value}_length_{self.length_positional_encodings}.pt"
        return os.path.join(self.processed_save_dir, pe_filename)

    @property
    def positional_encodings_are_generated(self) -> bool:
        return os.path.exists(self.positional_encodings_path)

    def generate_and_save_molecules(self) -> None:
        print("Generating and saving ZINC molecules...")
        # Create folder where the molecules will be saved
        os.makedirs(self.processed_save_dir, exist_ok=True)
        os.makedirs(self.split_path(), exist_ok=True)
        # Load the smiles datasets
        train_mols_path = os.path.join(self.raw_save_dir, "smiles_train.txt")
        val_mols_path = os.path.join(self.raw_save_dir, "smiles_val.txt")
        test_mols_path = os.path.join(self.raw_save_dir, "smiles_test.txt")
        with open(train_mols_path, 'r') as f:
            train_mols = f.read().split('\n')
        with open(val_mols_path, 'r') as f:
            val_mols = f.read().split('\n')
        with open(test_mols_path, 'r') as f:
            test_mols = f.read().split('\n')
        # Load the graph datasets from the Benchmarking GNNs repository
        molecules_zinc_full_graph_ds_path = os.path.join(self.raw_save_dir, 'molecules', 'zinc_full')
        with open(molecules_zinc_full_graph_ds_path + '/train.pickle', 'rb') as f:
            train_full_zinc_ds = pickle.load(f)
        with open(molecules_zinc_full_graph_ds_path + '/val.pickle', 'rb') as f:
            val_full_zinc_ds = pickle.load(f)
        with open(molecules_zinc_full_graph_ds_path + '/test.pickle', 'rb') as f:
            test_full_zinc_ds = pickle.load(f)
        # Load the splits
        train_idx = (
            pd.read_csv(self.raw_save_dir + "/train.index", header=None)
            .to_numpy()
            .flatten()
        )
        val_idx = (
            pd.read_csv(self.raw_save_dir + "/val.index", header=None)
            .to_numpy()
            .flatten()
        )
        test_idx = (
            pd.read_csv(self.raw_save_dir + "/test.index", header=None)
            .to_numpy()
            .flatten()
        )
        # Now we combine the logP_SA_cycle_normalized feature and the smiles into three different dataframes
        train_df = combine_logP_SA_cycle_normalized_and_smiles(train_mols, train_full_zinc_ds, train_idx)
        val_df = combine_logP_SA_cycle_normalized_and_smiles(val_mols, val_full_zinc_ds, val_idx)
        test_df = combine_logP_SA_cycle_normalized_and_smiles(test_mols, test_full_zinc_ds, test_idx)
        all_proc_molecules, all_proc_neighb_matrices = [], []
        # For each split, process its molecules and add them to the list
        for chunk_raw_dataset in [train_df, val_df, test_df]:
            print(f"Processing chunk of {len(chunk_raw_dataset)} molecules...")
            molecules, neighborhood_matrices = self.process_batch_molecules(
                chunk_raw_dataset
            )
            all_proc_molecules.extend(molecules)
            all_proc_neighb_matrices.extend(neighborhood_matrices)
        # Now generate the splits.
        train_indices = torch.tensor(range(len(train_df)))
        val_indices = torch.tensor(
            range(len(train_df), len(train_df) + len(val_df))
        )
        test_indices = torch.tensor(
            range(
                len(train_df) + len(val_df),
                len(train_df) + len(val_df) + len(test_df),
            )
        )
        # Save the molecules, the neighborhood matrices, and the splits
        torch.save(all_proc_molecules, self.molecules_path)
        torch.save(all_proc_neighb_matrices, self.neighborhood_matrices_path)
        torch.save(train_indices, self.split_path("train"))
        torch.save(val_indices, self.split_path("val"))
        torch.save(test_indices, self.split_path("test"))

    def generate_positional_encodings(self) -> None:
        print("Generating positional encodings for the dataset...")
        pes = []
        for idx in tqdm(range(len(self))):
            cell_complex = self._molecules[idx]
            pe = get_positional_encodings(
                t_complex=cell_complex,
                pe_type=self.positional_encoding_type,
                length_positional_encodings=self.length_positional_encodings,
            )
            pes.append(pe)
        torch.save(pes, self.positional_encodings_path)

    def load_molecules_and_splits(self) -> None:
        self._molecules = torch.load(self.molecules_path)
        self._neighborhood_matrices = torch.load(self.neighborhood_matrices_path)
        self._train_indices = torch.load(self.split_path("train"))
        self._val_indices = torch.load(self.split_path("val"))
        self._test_indices = torch.load(self.split_path("test"))

    def load_positional_encodings(self) -> None:
        self._pe = torch.load(self.positional_encodings_path)

    def process(self) -> None:
        if not self.is_raw_data_downloaded() or self.force_reload:
            self.download_raw_data()
        if not self.molecules_are_generated or self.force_reload:
            self.generate_and_save_molecules()
        # Load molecules, neighborhood matrices, and splits
        print("Loading molecules and splits...")
        self.load_molecules_and_splits()
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_positional_encodings()
        # Load positional encodings
        print("Loading positional encodings...")
        self.load_positional_encodings()

    def set_transform(self, transform):
        raise NotImplementedError(
            "Transforms have not been implemented yet for ZINC dataset"
        )
