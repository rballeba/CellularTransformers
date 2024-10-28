import os
import zipfile
from typing import Optional, Any

import torch
from jaxtyping import Int
from torch_geometric.data import Data
from torch_geometric.data import download_url

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData
from positional_encodings.PositionalEncodings import PositionalEncodingsType, get_positional_encodings
from utils import execute_multithread_with_block


class Fusion360Segmentation(BaseDataset):
    """
    The fusion 360 Gallery Dataset (https://github.com/AutodeskAILab/Fusion360GalleryDataset)
    contains rich 2D and 3D geometry data derived from parametric CAD models. Concretely, this class implements
    the segmentation subdataset of the Fusion 360 Gallery Dataset, used originally in https://arxiv.org/abs/2104.00706.
    """

    def __init__(self,
                 dataset_modality: DataModality,
                 length_positional_encodings: int = 8,
                 save_dir_root: str = "./data",
                 positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 force_reload: bool = False):
        super().__init__(
            task_modality=TaskModality.SIMPLEX_SEGMENTATION,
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

    @property
    def raw_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "fusion360_segmentation_raw")

    @property
    def processed_save_dir(self) -> str:
        return os.path.join(self.save_dir_root, "fusion360_segmentation_processed")

    @property
    def length_file(self) -> str:
        return os.path.join(self.processed_save_dir, "length.pt")

    @property
    def raw_mesh_path(self) -> str:
        return os.path.join(self.raw_save_dir_unzipped, "meshes")

    @property
    def raw_brep_step_path(self) -> str:
        return os.path.join(self.raw_save_dir_unzipped, "breps", "step")

    @property
    def raw_brep_seg_path(self) -> str:
        return os.path.join(self.raw_save_dir_unzipped, "breps", "seg")

    def __len__(self):
        if self.length is None:
            self.length = int(torch.load(self.length_file))
        return self.length

    def meshes_path(self, idx: Optional[int] = None) -> str:
        base_path = os.path.join(self.processed_save_dir, "meshes")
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

    @property
    def meshes_are_generated(self) -> bool:
        return (
                os.path.exists(self.meshes_path())
                and os.path.exists(self.length_file)
                and os.path.exists(self.neighborhood_matrices_path())
                and os.path.exists(self.split_path())
        )

    def positional_encodings_path(self, idx: Optional[int] = None) -> str:
        pe_folder_name = f"{self.positional_encoding_type.value}_length_{self.length_positional_encodings}"
        base_path = os.path.join(
            self.processed_save_dir, "positional_encodings", pe_folder_name
        )
        if idx is not None:
            base_path = os.path.join(base_path, f"{idx}.pt")
        return base_path

    @property
    def positional_encodings_are_generated(self) -> bool:
        return os.path.exists(self.positional_encodings_path())

    @property
    def raw_save_dir_unzipped(self) -> str:
        return os.path.join(self.raw_save_dir, "s2.0.1", "s2.0.1")

    def download_and_extract_raw_datasets(self):
        file_url = 'https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/segmentation/s2.0.1/s2.0.1.zip'
        file_name = "fusion360_segmentation_raw.zip"
        file_path = os.path.join(self.raw_save_dir, file_name)  # Path to save the zip file
        os.makedirs(self.raw_save_dir, exist_ok=True)
        # Download the file
        if not os.path.exists(file_path):
            download_url(file_url, self.raw_save_dir, log=True, filename=file_name)
            print("Fusion360 segmentation dataset downloaded.")
        # Extract the file
        if not os.path.exists(self.raw_save_dir_unzipped):
            print("Extracting Fusion360 segmentation dataset...")
            os.makedirs(self.raw_save_dir_unzipped, exist_ok=True)
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_save_dir_unzipped)
            print("Fusion360 segmentation dataset extracted.")

    def process_single_mesh(self, args: Any):
        # TODO: Change args for multiprocessing
        pass

    def generate_and_save_meshes(self, max_workers: int = 8) -> None:
        print("Loading raw Fusion360 segmentation dataset...")
        self.download_and_extract_raw_datasets()
        print("Raw Fusion360 segmentation dataset loaded. Generating cell complex dataset...")
        """
        os.makedirs(self.processed_save_dir, exist_ok=True)
        # Create folders were the data will be saved.
        os.makedirs(self.meshes_path(), exist_ok=True)  # Create molecules folder.
        os.makedirs(
            self.neighborhood_matrices_path(), exist_ok=True
        )  # Create neighborhood matrices.
        # Save the length of the dataset
        pass  # TODO
        # Process all the meshes and generate cellular_data complexes from it.
        # Prepare arguments for parallel processing.
        max_workers = min(
            max_workers, os.cpu_count()
        )  # Number of workers used during preprocessing.
        print("Preparing meshes for parallel processing...")
        args_list = []  # TODO: Prepare list for process single mesh
        print("Processing meshes...")
        execute_multithread_with_block(self.process_single_mesh, args_list, max_workers)
        # Finally, save splits
        pass  # TODO
        print("Fusion360 segmentation cell dataset generated.")
        """

    def process_single_positional_encoding(self, i: int) -> None:
        cell_complex = torch.load(self.meshes_path(i))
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
            max_workers, os.cpu_count()
        )  # Number of workers used during preprocessing.
        execute_multithread_with_block(self.process_single_positional_encoding, range(len(self)), max_workers)

    @property
    def features_length(self) -> dict[int, int]:
        # pass # TODO We need to implement this properly
        return {0: 3, 1: 3, 2: 3}

    def process(self) -> None:
        if not self.meshes_are_generated or self.force_reload:
            self.generate_and_save_meshes()
        # Most important thing is the length of the dataset. If the molecules have been already generated,
        # we can safely load the length
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_and_save_positional_encodings()

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for PCQM4Mv2 dataset"
        )

    def to_cell_complex(self, index) -> CellComplexData:
        pass  # TODO We need to implement this properly

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for PCQM4Mv2 dataset"
        )

    @property
    def label_length(self) -> int:
        pass  # TODO: We need to implement this properly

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
