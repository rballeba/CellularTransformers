from typing import Optional, Callable

from lightning import LightningDataModule
from torch.utils.data import DataLoader

from datasets.BaseDataset import BaseDataset
from datasets.DataTypes import NeighborhoodMatrixType
from datasets.SubsetWithTransforms import SubsetWithTransforms
from datasets.dataloaders.Common import get_dataloader


class BaseDataModule(LightningDataModule):
    """
    DataModule class used to handle the data loading and splitting in the experiments. It uses a BaseDataset instance
    to load the data and split it into training, validation, and test sets. DataLoaders are created taking into account
    the specific modality of the dataset (see DataModality in BaseDataset.py) and the batch size. In this way,
    the DataModule is agnostic to the data modality and can be used in all the experiments.
    """

    def __init__(
            self, dataset: BaseDataset, batch_size: int, num_workers_per_dataloader: int = 4,
            train_transforms: Optional[Callable] = None,
            neighborhood_matrices_used: Optional[list[NeighborhoodMatrixType]] = None
    ):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers_per_dataloader = num_workers_per_dataloader
        # Split version of the dataset. Created during the DataModule setup.
        self.train_dataset, self.val_dataset, self.test_dataset = None, None, None
        self.train_transforms = train_transforms
        self.neighborhood_matrices_used = neighborhood_matrices_used

    def setup(self, stage: str) -> None:
        self.dataset.setup()
        # BaseDataset contains methods to return the training, validation and test indices.
        # We use them to split the dataset. We assume that we always have training and test indices.
        self.train_dataset = SubsetWithTransforms(self.dataset, self.dataset.train_indices, self.train_transforms)
        # The dataset may not have validation indices. In this case, we expect to receive a None from the property.
        self.val_dataset = (
            SubsetWithTransforms(self.dataset, self.dataset.valid_indices)
            if self.dataset.valid_indices is not None
            else None
        )
        self.test_dataset = SubsetWithTransforms(self.dataset, self.dataset.test_indices)

    def train_dataloader(self) -> DataLoader:
        return get_dataloader(
            self.train_dataset,
            dataset_modality=self.dataset.dataset_modality,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers_per_dataloader,
            neighborhood_matrices_used=self.neighborhood_matrices_used
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            return None
        return get_dataloader(
            self.val_dataset,
            dataset_modality=self.dataset.dataset_modality,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers_per_dataloader,
            neighborhood_matrices_used=self.neighborhood_matrices_used
        )

    def test_dataloader(self) -> DataLoader:
        return get_dataloader(
            self.test_dataset,
            dataset_modality=self.dataset.dataset_modality,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers_per_dataloader,
            neighborhood_matrices_used=self.neighborhood_matrices_used
        )
