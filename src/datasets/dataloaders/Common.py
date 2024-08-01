from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GraphDataLoader

from datasets.BaseDataset import BaseDataset, DataModality
from datasets.dataloaders.CellularDataLoader import CellularDataLoader
from datasets.dataloaders.SimplicialDataLoader import SimplicialDataLoader


def get_dataloader(dataset: BaseDataset, **kwargs) -> DataLoader:
    """
    Returns a DataLoader instance of dataset. This DataLoader instance is
    specific to the modality of the dataset, return a DataLoader from PyTorch Geometric
    if the dataset is a graph, or a CellularDataLoader or SimplicialDataLoader if the
    dataset is a cell complex or simplicial complex, respectively.
    :param dataset: BaseDataset instance. Usually a subset of a full dataset.
    :param kwargs: Extra arguments for the DataLoader instance. Common arguments are batch_size and shuffle.
    :return: DataLoader instance.
    """
    match dataset.dataset_modality:
        case DataModality.GRAPH:
            return GraphDataLoader(dataset, **kwargs)
        case DataModality.CELL_COMPLEX:
            return CellularDataLoader(dataset, **kwargs)
        case DataModality.SIMPLICIAL_COMPLEX:
            return SimplicialDataLoader(dataset, **kwargs)
        case _:
            raise ValueError(f"Unknown dataset modality {dataset.dataset_modality}")
