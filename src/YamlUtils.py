from typing import Any, IO

import yaml

from expressivity.Configs import SRExperimentConfig
from positional_encodings.PositionalEncodings import PositionalEncodingsType
from training.Configs import (
    ExperimentConfig,
    ModelConfig,
    DatasetConfig,
    OptimizerConfig,
    SchedulerConfig,
    DatasetInputPreprocessingLayerConfig, TrainTransformsConfig,
)
from training.losses.LossType import LossType
from training.metrics.MetricType import MetricType


def load_yaml(file_path: str) -> dict[str, Any]:
    with open(file_path, "r") as file:
        return yaml.load(file, NestedYamlLoader)


class NestedYamlLoader(yaml.SafeLoader):
    def __init__(self, stream: IO):
        super(NestedYamlLoader, self).__init__(stream)

    def include(self, node: yaml.Node) -> dict[str, Any]:
        filename = self.construct_scalar(node)
        with open(filename, "r") as f:
            return yaml.load(f, NestedYamlLoader)


# We add this line to be able to use the !include tag during recursivity
NestedYamlLoader.add_constructor("!include", NestedYamlLoader.include)


def load_experiment_config(yaml_file: str) -> "ExperimentConfig":
    """
    Loads an ExperimentConfig object from a yaml configuration file file.
    :param yaml_file: str Path to the yaml file containing the ExperimentConfig.
    :return: ExperimentConfig The ExperimentConfig object.
    """
    with open(yaml_file, "r") as file:
        config = yaml.load(file, NestedYamlLoader)
    # Optional parameters
    if "train_transforms_config" not in config or config["train_transforms_config"] is None:
        train_transforms_config = None
    else:
        train_transforms_config = TrainTransformsConfig(
            class_paths=config["train_transforms_config"]["class_paths"],
            init_args=config["train_transforms_config"]["init_args"],
        )

    return ExperimentConfig(
        ModelConfig(
            class_path=config["model_config"]["class_path"],
            init_args=config["model_config"]["init_args"],
        ),
        DatasetConfig(
            class_path=config["dataset_config"]["class_path"],
            init_args=config["dataset_config"]["init_args"],
        ),
        OptimizerConfig(
            class_path=config["optimizer_config"]["class_path"],
            init_args=config["optimizer_config"]["init_args"],
        ),
        SchedulerConfig(
            class_path=config["scheduler_config"]["class_path"],
            step=config["scheduler_config"]["step"],
            init_args=config["scheduler_config"]["init_args"],
        ),
        DatasetInputPreprocessingLayerConfig(
            class_path=config["dataset_input_preprocessing_layer_config"]["class_path"],
            init_args=config["dataset_input_preprocessing_layer_config"]["init_args"],
        ),
        train_transforms_config,
        save_path=config["save_path"],
        batch_size=config["batch_size"],
        max_epochs=config["max_epochs"],
        random_seed=config["random_seed"],
        num_workers_per_dataloader=config["num_workers_per_dataloader"],
        gradient_clip=config["gradient_clip"],
        accumulate_grad_batches=config["accumulate_grad_batches"],
        number_of_trials=config["number_of_trials"],
        metric_type=MetricType(config["metric_type"]),
        loss_type=LossType(config["loss_type"]),
    )


def load_sr_experiment_config(yaml_file: str) -> "SRExperimentConfig":
    """
    Loads an SRExperimentConfig object from a yaml configuration file.
    :param yaml_file: str Path to the yaml file containing the SRExperimentConfig.
    :return: SRExperimentConfig The SRExperimentConfig object.
    """
    with open(yaml_file, "r") as file:
        config = yaml.load(file, NestedYamlLoader)

    return SRExperimentConfig(
        ModelConfig(
            class_path=config["model_config"]["class_path"],
            init_args=config["model_config"]["init_args"],
        ),
        save_path=config["save_path"],
        name_experiment=config["name_experiment"],
        raw_sr_data_path=config["raw_sr_data_path"],
        batch_size=config["batch_size"],
        random_seeds=config["random_seeds"],
        num_workers_per_dataloader=config["num_workers_per_dataloader"],
        length_positional_encodings=config["length_positional_encodings"],
        save_dataset_path=config["save_dataset_path"],
        positional_encodings_type=PositionalEncodingsType(config["positional_encodings_type"]),
    )


def load_dataset_config(config_path: str) -> DatasetConfig:
    with open(config_path, "r") as file:
        config_data = yaml.safe_load(file)
    return DatasetConfig(**config_data)
