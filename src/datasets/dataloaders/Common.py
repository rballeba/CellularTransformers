from torch.utils.data import DataLoader, Dataset
from torch_geometric.loader import DataLoader as GraphDataLoader

from datasets.BaseDataset import DataModality
from datasets.dataloaders.CellularDataLoader import CellularDataLoader
from datasets.dataloaders.SimplicialDataLoader import SimplicialDataLoader
from measuring_execution_time import neighborhood_matrices_used


def get_dataloader(
        dataset: Dataset, dataset_modality: DataModality, **kwargs
) -> DataLoader:
    """
    Returns a DataLoader instance of dataset. This DataLoader instance is
    specific to the modality of the dataset, return a DataLoader from PyTorch Geometric
    if the dataset is a graph, or a CellularDataLoader or SimplicialDataLoader if the
    dataset is a cell complex or simplicial complex, respectively.
    :param dataset: BaseDataset instance. Usually a subset of a full dataset.
    :param dataset_modality: Modality of the dataset.
    :param kwargs: Extra arguments for the DataLoader instance. Common arguments are batch_size and shuffle.
    :return: DataLoader instance.
    """
    # Get the neighborhood matrices used in the model. Parameter used only on the cell complex modality.
    neighborhood_matrices_used = kwargs.get("neighborhood_matrices_used", None)
    match dataset_modality:
        case DataModality.GRAPH:
            return GraphDataLoader(dataset, **kwargs)
        case DataModality.CELL_COMPLEX:
            return CellularDataLoader(dataset, neighborhood_matrices_used=neighborhood_matrices_used,
                                      **kwargs)
        case DataModality.SIMPLICIAL_COMPLEX:
            return SimplicialDataLoader(dataset, **kwargs)
        case _:
            raise ValueError(f"Unknown dataset modality {dataset_modality}")
