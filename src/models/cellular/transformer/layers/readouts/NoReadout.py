import torch
from jaxtyping import Float

from models.cellular.transformer.layers.readouts.BaseReadout import BaseReadout


class NoReadout(BaseReadout):
    def forward(
        self,
        x: dict[int, Float[torch.Tensor, "..."], ...],
        x_belongings: dict[int, list[int]],
    ) -> dict[int, Float[torch.Tensor, "..."], ...] | Float[torch.Tensor, "..."]:
        return x

    @property
    def is_global(self):
        return True
