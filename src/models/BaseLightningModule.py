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


class BaseLightningModule(L.LightningModule):
    def __init__(self, model: BaseModel, task_modality: TaskModality, learning_rate: float = 1e-3):
        super().__init__()
        self.model = model
        self.task_modality = task_modality
        self.learning_rate = learning_rate

        self.loss_fn, self.metric = get_loss_and_metric(task_modality, model.label_length)

    def forward(self, x: CellComplexData | SimplicialComplexData | Data) -> Float[torch.Tensor, "..."]:
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("val_loss", loss)
        self.metric(y_hat, y)
        self.log(f"val_{self.metric.__class__.__name__.lower()}", self.metric)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("test_loss", loss)
        self.metric(y_hat, y)
        self.log(f"test_{self.metric.__class__.__name__.lower()}", self.metric)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
