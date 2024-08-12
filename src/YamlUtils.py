import os
from typing import Any, IO

import yaml

from training.Configs import ExperimentConfig, ModelConfig, DatasetConfig, OptimizerConfig, SchedulerConfig


def load_yaml(file_path: str) -> dict[str, Any]:
    with open(file_path, "r") as file:
        return yaml.load(file, NestedYamlLoader)


class NestedYamlLoader(yaml.SafeLoader):
    def __init__(self, stream: IO):
        self._root = os.path.split(stream.name)[0]
        super(NestedYamlLoader, self).__init__(stream)

    def include(self, node: yaml.Node) -> dict[str, Any]:
        filename = os.path.join(self._root, self.construct_scalar(node))
        with open(filename, 'r') as f:
            return yaml.load(f, NestedYamlLoader)

    def enum_constructor(self, node: yaml.Node) -> Any:
        value = self.construct_scalar(node)
        for enum_class in _available_enums:
            try:
                return enum_class[value]
            except KeyError:
                pass
        raise ValueError(f"Unknown enum value: {value}")


# We add this line to be able to use the !include tag during recursivity
NestedYamlLoader.add_constructor('!include', NestedYamlLoader.include)


def load_experiment_config(yaml_file: str) -> "ExperimentConfig":
    """
    Loads an ExperimentConfig object from a yaml configuration file file.
    :param yaml_file: str Path to the yaml file containing the ExperimentConfig.
    :return: ExperimentConfig The ExperimentConfig object.
    """
    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)

    return ExperimentConfig(
        ModelConfig(class_path=config["model_config"]["class_path"], init_args=config["model_config"]["init_args"]),
        DatasetConfig(class_path=config["dataset_config"]["class_path"],
                      init_args=config["dataset_config"]["init_args"]),
        OptimizerConfig(class_path=config["optimizer_config"]["class_path"],
                        init_args=config["optimizer_config"]["init_args"]),
        SchedulerConfig(class_path=config["scheduler_config"]["class_path"],
                        step=config["scheduler_config"]["step"],
                        init_args=config["scheduler_config"]["init_args"])
    )


def load_dataset_config(config_path: str) -> DatasetConfig:
    with open(config_path, "r") as file:
        config_data = yaml.safe_load(file)
    return DatasetConfig(**config_data)
