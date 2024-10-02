from enum import Enum

from models.cellular.transformer.layers.readouts.AllGlobalAddPooling import AllGlobalAddPooling
from models.cellular.transformer.layers.readouts.GlobalAddPooling import (
    GlobalAddPooling,
)
from models.cellular.transformer.layers.readouts.GlobalMaxPooling import GlobalMaxPooling
from models.cellular.transformer.layers.readouts.GlobalMeanPooling import GlobalMeanPooling
from models.cellular.transformer.layers.readouts.NoReadout import NoReadout


class Readout(Enum):
    GLOBAL_ADD_POOLING = "global_add_pool"
    ALL_GLOBAL_ADD_POOLING = "all_global_add_pool"
    GLOBAL_MEAN_POOLING = "global_mean_pool"
    GLOBAL_MAX_POOLING = "global_max_pool"
    NO_READOUT = "no_readout"


def get_readout_layer(readout_type: Readout):
    match readout_type:
        case Readout.GLOBAL_ADD_POOLING:
            return GlobalAddPooling()
        case Readout.GLOBAL_MEAN_POOLING:
            return GlobalMeanPooling()
        case Readout.GLOBAL_MAX_POOLING:
            return GlobalMaxPooling()
        case Readout.NO_READOUT:
            return NoReadout()
        case Readout.ALL_GLOBAL_ADD_POOLING:
            return AllGlobalAddPooling()

        case _:
            raise ValueError(f"Readout layer type {readout_type} not recognized.")
