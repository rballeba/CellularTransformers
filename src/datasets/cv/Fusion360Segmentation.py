import json
import os
import zipfile
from typing import Optional, Callable

import numpy as np
import torch
from jaxtyping import Int, Float
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.data import download_url

from datasets.BaseDataset import BaseDataset, DataModality, TaskModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData
from datasets.cv.brep.BRepNetExtractor import BRepNetExtractor
from datasets.cv.brep.CellComplexBRep import generate_enumerated_cell_complex, CellComplexBRep, FaceBRep
from datasets.cv.brep.Neighborhoods import get_all_neighborhood_matrices
from positional_encodings.PositionalEncodings import PositionalEncodingsType, get_positional_encodings
from utils import execute_multithread_with_block


def extract_signals(cell_complex: CellComplexBRep) \
        -> dict[int, Float[torch.Tensor, "..."]]:
    signals = dict()
    signals[0] = cell_complex.vertex_signals_block
    if cell_complex.dim >= 1:
        signals[1] = cell_complex.edge_signals_block
    if cell_complex.dim >= 2:
        signals[2] = cell_complex.face_signals_block
    return signals


def process_face_labels_for_cell_representation(cell_complex: CellComplexBRep,
                                                face_labels: dict[FaceBRep, Float[torch.Tensor, "..."]]) \
        -> dict[int, int]:
    face_labels_ordered = [None] * len(face_labels)
    for face, label in face_labels.items():
        face_labels_ordered[cell_complex.face_to_index[face]] = label
    return torch.stack(face_labels_ordered)


class Fusion360Segmentation(BaseDataset):
    """
    The fusion 360 Gallery Dataset (https://github.com/AutodeskAILab/Fusion360GalleryDataset)
    contains rich 2D and 3D geometry data derived from parametric CAD models. Concretely, this class implements
    the segmentation subdataset of the Fusion 360 Gallery Dataset, used originally in https://arxiv.org/abs/2104.00706.
    """

    labels_per_class = [266947, 82937, 67554, 12315, 52749, 15478, 27654, 435]

    class_weights = torch.tensor([0.24633588315283558, 0.7928744106972763, 0.9734231133611629, 5.339717823792124,
                                  1.2466326375855465, 4.2485220958780205, 2.377906451146308, 151.1692528735632])

    def __init__(self,
                 dataset_modality: DataModality,
                 length_positional_encodings: int = 8,
                 save_dir_root: str = "./data",
                 positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 force_reload: bool = False,
                 processing_workers: int = 16,
                 transform: Optional[Callable] = None):
        super().__init__(
            task_modality=TaskModality.FACE_SEGMENTATION,
            dataset_modality=dataset_modality,
        )

        # Feature schema: It defines which features we want to extract from each example. Currently, we add all possible
        # features that were extracted in the brepnet paper.
        self.feature_schema = {
            "face_features": [
                "Plane",
                "Cylinder",
                "Cone",
                "SphereFaceFeature",
                "TorusFaceFeature",
                "FaceAreaFeature",
                "RationalNurbsFaceFeature"
            ],  # These features cannot be augmented
            "edge_features": [
                "Concave edge",
                "Convex edge",
                "Smooth",
                "EdgeLengthFeature",
                "CircularEdgeFeature",
                "ClosedEdgeFeature",
                "EllipticalEdgeFeature",
                "NonRationalBSplineEdgeFeature",
                "RationalBSplineEdgeFeature",
                "StraightEdgeFeature"
            ],  # Only EdgeLengthFeature could be augmented. Still, it depends a lot on the transformation.
            "coedge_features": [
                "ReversedCoEdgeFeature"
            ]  # Feature cannot be augmented.
        }
        '''
        The features for the vertices are as follows (in the same order):
        x, y, z -> positions of each vertex in the 3D space. 3D
        tolerance -> Tolerance of the vertex. Cannot be augmented. 1D
        orientation of the vertex: 1, -1, 0.0, 2.0. Cannot be augmented. 1D
        dx, dy, dz: Translation components before augmentation. Maybe can be augmented.
        num_connected_edges: The number of edges connected to the vertex. 1D. Cannot be augmented.
        '''
        # Parameters
        self.force_reload = force_reload
        self.save_dir_root = save_dir_root
        self.length_positional_encodings = length_positional_encodings
        self.positional_encoding_type = positional_encoding_type
        self.processing_workers = processing_workers
        self.transform = transform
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

    @property
    def train_test_official_split_path(self) -> str:
        return os.path.join(self.raw_save_dir_unzipped, "train_test.json")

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
            assert mode in ["train", "val", "test"]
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

    def process_single_mesh(self, args: tuple[int, str]) -> None:
        i, stp_mesh_path = args
        step_file = os.path.join(self.raw_brep_step_path, stp_mesh_path)
        assert os.path.exists(step_file), f"Steps file not found: {step_file}"
        # Now we compute features
        extractor = BRepNetExtractor(step_file=step_file,
                                     feature_schema=self.feature_schema)
        extractor.process()
        # Now we generate the cell complex
        cell_complex, face_labels = generate_enumerated_cell_complex(extractor)
        torch.save((cell_complex, face_labels), self.meshes_path(i))
        # Generate and save neighborhood matrices
        neighborhood_matrices = get_all_neighborhood_matrices(cell_complex)
        torch.save(neighborhood_matrices, self.neighborhood_matrices_path(i))

    def obtain_step_filenames(self) -> list[str]:
        stp_files = [filepath for filepath in os.listdir(self.raw_brep_step_path) if filepath.endswith(".stp")]
        return stp_files

    def obtain_length_from_raw_data(self) -> int:
        stp_files = self.obtain_step_filenames()
        return len(stp_files)

    def obtain_indices_splits(self, args_list: list[tuple[int, str]], val_percentage: float = 0.1875) \
            -> dict[str, Int[torch.Tensor, "number_of_samples"]]:
        with open(self.train_test_official_split_path, "r") as f:
            splits = json.load(f)
        index_for_mesh = {stp_mesh: i for i, stp_mesh in args_list}
        train_indices = np.array([index_for_mesh[f"{stp_mesh}.stp"] for stp_mesh in splits["train"]])
        test_indices = np.array([index_for_mesh[f"{stp_mesh}.stp"] for stp_mesh in splits["test"]])
        # Now we split the train into 1-val_percentage and val_percentage percentage examples for train and val, respectively.
        train_indices, val_indices = train_test_split(train_indices, test_size=val_percentage, random_state=42)
        return {
            "train": torch.from_numpy(train_indices),
            "test": torch.from_numpy(test_indices),
            "val": torch.from_numpy(val_indices)
        }

    def regenerate_splits(self, val_percentage: float) -> None:
        args_list = list(enumerate(self.obtain_step_filenames()))
        splits = self.obtain_indices_splits(args_list, val_percentage)
        torch.save(splits["train"], self.split_path("train"))
        torch.save(splits["test"], self.split_path("test"))
        torch.save(splits["val"], self.split_path("val"))

    def generate_and_save_meshes(self, max_workers: int = 8) -> None:
        print("Loading raw Fusion360 segmentation dataset...")
        self.download_and_extract_raw_datasets()
        print("Raw Fusion360 segmentation dataset loaded. Generating cell complex dataset...")
        os.makedirs(self.processed_save_dir, exist_ok=True)
        # Create folders were the data will be saved.
        os.makedirs(self.meshes_path(), exist_ok=True)  # Create meshes folder.
        os.makedirs(
            self.neighborhood_matrices_path(), exist_ok=True
        )  # Create neighborhood matrices.
        # Save the length of the dataset
        len_ds = self.obtain_length_from_raw_data()
        torch.save(len_ds, self.length_file)
        # Process all the meshes and generate cellular_data complexes from it.
        # Prepare arguments for parallel processing.
        max_workers = min(
            max_workers, os.cpu_count()
        )  # Number of workers used during preprocessing.
        print("Preparing meshes for parallel processing...")
        args_list = list(enumerate(self.obtain_step_filenames()))
        print("Processing meshes...")
        execute_multithread_with_block(self.process_single_mesh, args_list, max_workers)
        # Finally, save splits
        os.makedirs(self.split_path(), exist_ok=True)
        splits = self.obtain_indices_splits(args_list)
        torch.save(splits["train"], self.split_path("train"))
        torch.save(splits["test"], self.split_path("test"))
        torch.save(splits["val"], self.split_path("val"))
        print("Fusion360 segmentation cell dataset generated.")

    def process_single_positional_encoding(self, i: int) -> None:
        cell_complex, face_labels = torch.load(self.meshes_path(i))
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
        execute_multithread_with_block(self.process_single_positional_encoding, list(range(len(self))), max_workers)

    @property
    def features_length(self) -> dict[int, int]:
        return {0: 9, 1: 10, 2: 7}

    def process(self) -> None:
        if not self.meshes_are_generated or self.force_reload:
            self.generate_and_save_meshes(max_workers=self.processing_workers)
        # Most important thing is the length of the dataset. If the molecules have been already generated,
        # we can safely load the length
        if not self.positional_encodings_are_generated or self.force_reload:
            self.generate_and_save_positional_encodings(self.processing_workers)

    def to_data(self, index) -> Data:
        raise NotImplementedError(
            "Graph format has not been implemented yet for PCQM4Mv2 dataset"
        )

    def to_cell_complex(self, index) -> CellComplexData:
        cell_complex, face_labels = torch.load(self.meshes_path(index))
        neighborhood_matrices = torch.load(self.neighborhood_matrices_path(index))
        pe = torch.load(self.positional_encodings_path(index))
        signals = extract_signals(cell_complex)
        face_labels = process_face_labels_for_cell_representation(cell_complex, face_labels)
        # Set data
        other_features = dict()
        other_features["positional_encodings"] = pe
        other_features["y"] = face_labels
        cell_complex_data = CellComplexData(
            signals=signals,
            neighborhood_matrices=neighborhood_matrices,
            other_features=other_features,
        )
        if self.transform is not None:
            cell_complex_data = self.transform(cell_complex_data)
        return cell_complex_data

    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        raise NotImplementedError(
            "Simplicial complex format has not been implemented yet for Fusion360Segmentation dataset"
        )

    @property
    def label_length(self) -> int:
        return 8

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
            self._val_indices = torch.load(self.split_path("val"))
        return self._val_indices

    def set_transform(self, transform):
        self.transform = transform
