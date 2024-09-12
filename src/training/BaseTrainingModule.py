from enum import Enum
from functools import partial
from typing import Any, Callable

import lightning as L
import torch
import torch.nn.functional as F
from jaxtyping import Float
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRScheduler
from torch_geometric.data import Batch
from torchmetrics import MeanAbsoluteError, Accuracy, Metric
from torchmetrics.classification import BinaryAccuracy

from datasets.BaseDataset import TaskModality
from datasets.DataTypes import CellComplexData, SimplicialComplexData
from datasets.molecules.Molhiv import Molhiv
from models.BaseModel import BaseModel
from training.Configs import OptimizerConfig, SchedulerConfig
from training.losses.LossType import LossType
from training.losses.MolhivLosses import binary_cross_entropy_with_logits_molhiv
from training.losses.FocalLoss import binary_focal_loss
from training.metrics.MetricType import MetricType
from training.metrics.OGBMetric import OGBMetric
from utils import partial_class_initialization


class StepMode(Enum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"


def get_loss(loss_type: LossType) -> Callable:
    """
    Get the loss function.
    :param loss_type: LossType.
    :return: Loss function.
    """
    match loss_type:
        case LossType.CROSS_ENTROPY:
            return F.cross_entropy
        case LossType.MEAN_SQUARED_ERROR:
            return F.mse_loss
        case LossType.BINARY_CROSS_ENTROPY:
            return F.binary_cross_entropy_with_logits
        case LossType.MOLHIV_WEIGHTED_BINARY_CROSS_ENTROPY:
            return binary_cross_entropy_with_logits_molhiv
        case LossType.BINARY_FOCAL_LOSS:
            return binary_focal_loss
        case LossType.BINARY_FOCAL_LOSS_SMALL_IMPACT:
            return partial(binary_focal_loss, gamma=1.0)
        case _:
            raise ValueError(f"Unsupported loss type: {loss_type}")


def get_metric(metric_type: MetricType, label_length: int) -> Metric:
    """
    Get a metric instance based on the task modality.
    :param metric_type: Metric type.
    :param label_length: Length of the dataset labels.
    :return: Tuple with the loss function and metric.
    """
    match metric_type:
        case MetricType.MULTICLASS_ACCURACY:
            metric = Accuracy(task="multiclass", num_classes=label_length)
        case MetricType.MEAN_ABSOLUTE_ERROR:
            metric = MeanAbsoluteError()
        case MetricType.BINARY_ACCURACY:
            metric = BinaryAccuracy(threshold=0.5)
        case MetricType.OGB_MOLHIV_AUCROC:
            metric = OGBMetric("molhiv")
        case _:
            raise ValueError(f"Unsupported metric type: {metric_type}")
    return metric


def get_y(
    batch: CellComplexData | SimplicialComplexData | Batch,
) -> Float[torch.Tensor, "..."]:
    if isinstance(batch, CellComplexData):
        return batch.other_features["y"]
    elif isinstance(batch, Batch):
        return batch.y
    else:
        raise ValueError(f"Unsupported data type: {type(batch)}.")


class BaseTrainingModule(L.LightningModule):
    """
    We always require that the y values are in the other_features dictionary of the input data for CellComplexData
    instances. For Data instances, the y values are expected to be in the y attribute.
    """

    def __init__(
        self,
        model: BaseModel,
        task_modality: TaskModality,
        optimizer_config: OptimizerConfig,
        scheduler_config: SchedulerConfig,
        metric_type: MetricType,
        loss_type: LossType
    ):
        super().__init__()
        # Lightning special method to save hyperparameters and reload from checkpoint.
        self.save_hyperparameters()
        self.model = model
        self.task_modality = task_modality
        self.loss_fn = get_loss(loss_type)
        # Metrics for the different Module modalities
        self.train_metric = get_metric(metric_type, model.label_length)
        self.val_metric = get_metric(metric_type, model.label_length)
        self.test_metric = get_metric(metric_type, model.label_length)
        # Optimization configuration
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

    def forward(
        self, x: CellComplexData | SimplicialComplexData | Batch
    ) -> Float[torch.Tensor, "..."]:
        return self.model(x)

    def general_step(
        self,
        batch: CellComplexData | SimplicialComplexData | Batch,
        batch_idx: int,
        mode: StepMode,
    ):
        # Select the appropriate metric according to the mode.
        match mode:
            case StepMode.TRAIN:
                metric = self.train_metric
            case StepMode.VALID:
                metric = self.val_metric
            case StepMode.TEST:
                metric = self.test_metric
            case _:
                raise ValueError(f"Unsupported mode: {mode}")
        # Perform prediction, compute loss, and update the metric
        y_hat = self(batch).squeeze()
        y = get_y(batch).squeeze()
        loss = self.loss_fn(y_hat, y)
        metric.update(y_hat, y)
        # Log the generated metrics, including loss
        self.log(
            f"{mode.value}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch.batch_size,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{mode.value}_metric",
            metric,
            on_step=False,
            on_epoch=True,
            batch_size=batch.batch_size,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def training_step(
        self, batch: CellComplexData | SimplicialComplexData | Batch, batch_idx: int
    ) -> STEP_OUTPUT:
        return self.general_step(batch, batch_idx, StepMode.TRAIN)

    def validation_step(
        self, batch: CellComplexData | SimplicialComplexData | Batch, batch_idx: int
    ) -> STEP_OUTPUT:
        return self.general_step(batch, batch_idx, StepMode.VALID)

    def test_step(
        self, batch: CellComplexData | SimplicialComplexData | Batch, batch_idx: int
    ) -> STEP_OUTPUT:
        return self.general_step(batch, batch_idx, StepMode.TEST)

    def transfer_batch_to_device(
        self,
        batch: CellComplexData | SimplicialComplexData | Batch,
        device: torch.device,
        dataloader_idx: int,
    ) -> Any:
        return batch.to(device)

    def create_optimizer(self):
        optimizer_fn = partial_class_initialization(
            self.optimizer_config.class_path, **self.optimizer_config.init_args
        )
        return optimizer_fn(self.parameters())

    def create_scheduler(self, optimizer):
        scheduler_fn = partial_class_initialization(
            self.scheduler_config.class_path, **self.scheduler_config.init_args
        )
        return scheduler_fn(optimizer)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = self.create_optimizer()
        scheduler = self.create_scheduler(optimizer)
        interval = "step" if self.scheduler_config.step else "epoch"
        lr_scheduler_config = {"scheduler": scheduler, "interval": interval}
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}
