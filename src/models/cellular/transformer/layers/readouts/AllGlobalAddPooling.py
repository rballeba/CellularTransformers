import torch
import torch_geometric.nn as pyg_nn
from jaxtyping import Float

from models.cellular.transformer.layers.readouts.BaseReadout import BaseReadout


class AllGlobalAddPooling(BaseReadout):
    def forward(
        self,
        x: dict[int, Float[torch.Tensor, "..."], ...],
        x_belongings: dict[int, list[int]],
    ) -> dict[int, Float[torch.Tensor, "..."], ...] | Float[torch.Tensor, "..."]:
        readout_total = None
        for key in x.keys():
            if readout_total is None:
                readout_total = pyg_nn.global_add_pool(x[key], x_belongings[key])
            else:
                readout_total += pyg_nn.global_add_pool(x[key], x_belongings[key])
        return readout_total

    @property
    def is_global(self):
        return True
