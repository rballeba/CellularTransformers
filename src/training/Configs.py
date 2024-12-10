from dataclasses import dataclass

from torch_geometric.transforms import Compose

from models.BaseModel import BaseModel
from training.losses.LossType import LossType
from training.metrics.MetricType import MetricType
from utils import build_class


@dataclass
class ExperimentConfig:
    """
    Configuration for an individual experiment. It includes:
     - model_config: ModelConfig containing the model and the parameters to be passed to it
                     for the current experiment.
    - dataset_config: DatasetConfig containing the dataset and the parameters to be passed to it
                      for the current experiment.
    - optimizer_config: OptimizerConfig containing the optimizer and the parameters to be passed to it
                        for the current experiment.
    - scheduler_config: SchedulerConfig containing the scheduler and the parameters to be passed to it
                        for the current experiment.
    - dataset_input_preprocessing_layer_config: DatasetInputPreprocessingLayerConfig containing the dataset input
                                                 preprocessing layer and the parameters to be passed to it for the
                                                 current experiment.
    - train_transforms_config: TrainTransformsConfig containing the training transforms and the parameters to be passed
                                to them for the current experiment.
    - save_path: str The path where the model will be saved.
    - batch_size: int The batch size to be used for the current experiment. The same batch size will be used for
                      training, validation, and testing.
    - max_epochs: int The maximum number of epochs to be used for the current experiment.
    - random_seed: int The random seed to be used for the current experiment.
    - num_workers_per_dataloader: The number of workers to use in each dataloader (train/val/test).
    - gradient_clip: float The value to be used for gradient clipping. If 0.0, no gradient clipping will be used.
    - accumulate_grad_batches: int The number of batches to accumulate gradients before performing an optimization step.
    - number_of_trials: int The number of trials to be performed for the current experiment.
    - metric_type: MetricType The metric to be used to evaluate the model.
    - loss_type: LossType The loss to be used to train the model.
    """

    model_config: "ModelConfig"
    dataset_config: "DatasetConfig"
    optimizer_config: "OptimizerConfig"
    scheduler_config: "SchedulerConfig"
    dataset_input_preprocessing_layer_config: "DatasetInputPreprocessingLayerConfig"
    train_transforms_config: "TrainTransformsConfig"
    save_path: str
    batch_size: int
    max_epochs: int
    random_seed: int
    num_workers_per_dataloader: int
    gradient_clip: float
    accumulate_grad_batches: int
    number_of_trials: int
    metric_type: MetricType
    loss_type: LossType


@dataclass
class DatasetConfig:
    """
    Configuration for the dataset. class_path is the Dataset class, and init_args are the arguments to be passed to the
    dataset.
    """

    class_path: str
    init_args: dict

    def build_dataset(self):
        """
        Builds the dataset using the class_path and init_args.
        :return: Dataset A dataset instance.
        """
        dataset_builder = build_class(self.class_path, **self.init_args)
        return dataset_builder.build()


@dataclass
class ModelConfig:
    """
    Configuration for the model. class_path is the Model class, and init_args are the arguments to be passed to the
    model.
    """

    class_path: str
    init_args: dict

    def build_model(self) -> BaseModel:
        """
        Builds the model using the class_path and init_args.
        :return: BaseModel A model instance.
        """
        model_builder = build_class(self.class_path, **self.init_args)
        return model_builder.build()


@dataclass
class TrainTransformsConfig:
    """
    Configuration for the training transforms. class_paths is a list of the transform classes, and init_args are the
    arguments to be passed to the transforms.
    """

    class_paths: list[str]
    init_args: list[dict]

    def build_transforms(self):
        """
        Builds the transforms using the class_paths and init_args.
        :return: List[Callable] A list of transform instances.
        """
        transforms = []
        for class_path, init_args in zip(self.class_paths, self.init_args):
            if self.init_args is None:
                transforms.append(build_class(class_path))
            else:

                transforms.append(build_class(class_path, **init_args))
        if len(transforms) == 0:
            return None
        elif len(transforms) == 1:
            return transforms[0]
        else:
            return Compose(transforms)


@dataclass
class SchedulerConfig:
    """
    Configuration for the scheduler. class_path is the Scheduler class, init_args are the arguments to be passed to the
    scheduler, and step is a boolean indicating whether the scheduler should be called at every step or every epoch.
    """

    class_path: str
    step: bool
    init_args: dict


@dataclass
class OptimizerConfig:
    """
    Configuration for the optimizer. class_path is the Optimizer class, and init_args are the arguments to be passed to
    the optimizer.
    """

    class_path: str
    init_args: dict


@dataclass
class DatasetInputPreprocessingLayerConfig:
    """
    Configuration for the dataset input preprocessing layer. class_path is the DatasetInputPreprocessingLayer class, and
    init_args are the arguments to be passed to the layer.
    """

    class_path: str
    init_args: dict
