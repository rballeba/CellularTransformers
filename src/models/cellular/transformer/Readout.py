from enum import Enum

from models.cellular.transformer.layers.readouts.GlobalAddPooling import (
    GlobalAddPooling,
)
from models.cellular.transformer.layers.readouts.GlobalMeanPooling import GlobalMeanPooling


class Readout(Enum):
    GLOBAL_ADD_POOLING = "global_add_pool"
    GLOBAL_MEAN_POOLING = "global_mean_pool"


def get_readout_layer(readout_type: Readout):
    match readout_type:
        case Readout.GLOBAL_ADD_POOLING:
            return GlobalAddPooling()
        case Readout.GLOBAL_MEAN_POOLING:
            return GlobalMeanPooling()
        case _:
            raise ValueError(f"Readout layer type {readout_type} not recognized.")
