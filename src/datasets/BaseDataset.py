from abc import ABC, abstractmethod
from enum import Enum
from typing import final, Optional

import torch
from jaxtyping import Int
from torch.utils.data import Dataset
from torch_geometric.data import Data

from datasets.DataTypes import CellComplexData, SimplicialComplexData


class DataModality(Enum):
    GRAPH = "graph"
    CELL_COMPLEX = "cell_complex"
    SIMPLICIAL_COMPLEX = "simplicial_complex"


class TaskModality(Enum):
    WHOLE_INPUT_REGRESSION = "regression"
    WHOLE_INPUT_MULTICLASS_CLASSIFICATION = "classification"
    WHOLE_INPUT_BINARY_CLASSIFICATION = "regression"
    FACE_SEGMENTATION = "simplex_segmentation"


class BaseDataset(Dataset, ABC):
    """Base class for datasets. It allows to implement datasets that can be used in different data modalities, including
    graphs, cell complexes, and simplicial complexes. The modality of the Dataset instance is defined by the
    dataset_modality parameter, of type DataModality. BaseDataset also requires to set the task type of the problem
    (classification, regression...) from the enumeration TaskModality. This is done to allow users to know the type of
    the output they should produce.

    The datasets inheriting from BaseDataset should implement the following methods depending on the modalities they
    can be used in:
    - to_data: returns a PyTorch Geometric Data instance.
    - to_cell_complex: returns a CellComplexData instance.
    - to_simplicial_complex: returns a SimplicialComplexData instance.

    These methods are used in the __getitem__ method to return the data in the desired modality. The __getitem__ method
    should not be overwritten by the inheriting classes, as it manages the data retrieval based on the dataset modality.

    Also, each dataset should implement the following properties:
    - train_indices: returns the indices of the training samples as a tensor vector.
    - test_indices: returns the indices of the test samples as a tensor vector.
    - valid_indices: returns the indices of the validation samples as a tensor vector.
    - label_length: returns the length of the label used in the dataset. This is usually 1 for regression and binary
    classification and the number of classes for multilabel classification.
    - features_length: returns the length of the features used in the dataset.

    Additionally, the setup method can be implemented to set up the dataset after its initialization.
    This method is called by the LightningDataModule instance that uses the dataset, and it is usually not needed.
    """

    def __init__(self, dataset_modality: DataModality, task_modality: TaskModality):
        self.dataset_modality = dataset_modality
        self.task_modality = task_modality

    @abstractmethod
    def to_data(self, index) -> Data:
        pass

    @abstractmethod
    def to_cell_complex(self, index) -> CellComplexData:
        pass

    @abstractmethod
    def to_simplicial_complex(self, index) -> SimplicialComplexData:
        pass

    @property
    @abstractmethod
    def label_length(self) -> int:
        """
        Label length of the dataset. Usually, this is 1 for regression and binary classification and the number of
        classes for multilabel classification.
        :return: Length of the label used.
        """
        pass

    @property
    @abstractmethod
    def features_length(self) -> dict[int, int]:
        """
        Features length of the dataset for each dimension i. This is a dictionary where the keys are the dimensions
        and the values are the length of the features used for each dimension. For example, for i=0, the length
        of node features is returned. For i=1, the length of edge features is returned. It is not guaranteed
        that all dimensions have features, so it should not be treated as a list and keys must be considered.
        :return: Length of the features used for each dimension i.
        """

    @property
    @abstractmethod
    def train_indices(self) -> Int[torch.Tensor, "number_of_training_samples"]:
        """
        Returns the indices of the training samples.
        :return: A tensor of shape (number_of_training_samples,) with the indices of the training samples.
        """
        pass

    @property
    @abstractmethod
    def test_indices(self) -> Int[torch.Tensor, "number_of_test_samples"]:
        """
        Returns the indices of the test samples.
        :return: A tensor of shape (number_of_test_samples,) with the indices of the test samples.
        """
        pass

    @property
    @abstractmethod
    def valid_indices(
            self,
    ) -> Optional[Int[torch.Tensor, "number_of_validation_samples"]]:
        """
        Returns the indices of the validation samples, if existing.
        :return: A tensor of shape (number_of_validation_samples,) with the indices of the validation samples if
        they exist, None otherwise.
        """
        pass

    def setup(self):
        """
        Optional method to set up the dataset after its initialization. It is not called by the constructor,
        but by the LightningDataModule instance that uses the dataset.
        :return:
        """
        pass

    @abstractmethod
    def set_transform(self, transform):
        """
        Set the transform to be applied to the dataset.
        :param transform: The transform to be applied.
        :return:
        """
        pass

    @final
    def __getitem__(self, index) -> Data | CellComplexData | SimplicialComplexData:
        match self.dataset_modality:
            case DataModality.GRAPH:
                return self.to_data(index)
            case DataModality.CELL_COMPLEX:
                return self.to_cell_complex(index)
            case DataModality.SIMPLICIAL_COMPLEX:
                return self.to_simplicial_complex(index)
