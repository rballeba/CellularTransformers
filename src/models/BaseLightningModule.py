from typing import Any

import lightning as L
import torch
from jaxtyping import Float
from torch import nn
from torch_geometric.data import Data
from torchmetrics import MeanAbsoluteError, Accuracy, Metric
from torchmetrics.classification import BinaryAccuracy

from datasets.BaseDataset import TaskModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData
from models.BaseModel import BaseModel


def get_loss_and_metric(modality: TaskModality, label_length: int) -> tuple[nn.Module, Metric]:
    """
    Get the loss function and metric based on the task modality.
    :param modality: Task modality
    :param label_length: Length of the dataset labels.
    :return: Tuple with the loss function and metric.
    """
    match modality:
        case TaskModality.WHOLE_INPUT_MULTICLASS_CLASSIFICATION:
            loss = nn.CrossEntropyLoss()
            metric = Accuracy(task="multiclass", num_classes=label_length)
        case TaskModality.WHOLE_INPUT_REGRESSION:
            loss = nn.MSELoss()
            metric = MeanAbsoluteError()
        case TaskModality.WHOLE_INPUT_BINARY_CLASSIFICATION:
            loss = nn.BCEWithLogitsLoss()
            metric = BinaryAccuracy(threshold=0.5)
        case _:
            raise ValueError(f"Unsupported task modality: {modality}")
    return loss, metric


def get_y(batch: CellComplexData | SimplicialComplexData | Data) -> Float[torch.Tensor, "..."]:
    if isinstance(batch, CellComplexData):
        return batch.other_features["y"]
    elif isinstance(batch, Data):
        return batch.y
    else:
        raise ValueError(f"Unsupported data type: {type(batch)}.")


class BaseLightningModule(L.LightningModule):
    """
    We always require that the y values are in the other_features dictionary of the input data for CellComplexData
    instances. For Data instances, the y values are expected to be in the y attribute.
    """
    def __init__(self, model: BaseModel, task_modality: TaskModality, learning_rate: float = 1e-3):
        super().__init__()
        self.model = model
        self.task_modality = task_modality
        self.learning_rate = learning_rate

        self.loss_fn, self.metric = get_loss_and_metric(task_modality, model.label_length)

    def forward(self, x: CellComplexData | SimplicialComplexData | Data) -> Float[torch.Tensor, "..."]:
        return self.model(x)

    def training_step(self, batch: CellComplexData | SimplicialComplexData | Data, batch_idx: int):
        y_hat = self(batch)
        y = get_y(batch)
        loss = self.loss_fn(y_hat, y)
        # TODO: Here. Por aquí
        return loss

    def transfer_batch_to_device(self, batch: CellComplexData | SimplicialComplexData | Data,
                                 device: torch.device, dataloader_idx: int) -> Any:
        return batch.to(device)
