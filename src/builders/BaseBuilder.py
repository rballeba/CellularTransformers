from abc import ABC
from typing import Any


class BaseBuilder(ABC):
    """
    This class is used during the initialization of models and datasets from
    configuration files. Simply, extend it by implementing one builder per each model/dataset, and use it
    in the config files.
    """
    def build(self) -> Any:
        pass

