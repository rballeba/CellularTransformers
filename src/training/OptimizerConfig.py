from dataclasses import dataclass

import yaml


@dataclass
class SchedulerConfig:
    """
    Configuration for the scheduler. class_path is the Scheduler class, init_args are the arguments to be passed to the
    scheduler, and step is a boolean indicating whether the scheduler should be called at every step or every epoch.
    """
    class_path: str
    step: bool
    init_args: dict

    @classmethod
    def from_yaml(cls, yaml_file: str) -> "SchedulerConfig":
        with open(yaml_file, "r") as file:
            config = yaml.safe_load(file)
        return cls(**config)


@dataclass
class OptimizerConfig:
    """
    Configuration for the optimizer. class_path is the Optimizer class, and init_args are the arguments to be passed to
    the optimizer.
    """
    class_path: str
    init_args: dict

    @classmethod
    def from_yaml(cls, yaml_file: str) -> "OptimizerConfig":
        with open(yaml_file, "r") as file:
            config = yaml.safe_load(file)
        return cls(**config)
