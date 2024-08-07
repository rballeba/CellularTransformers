from typing import Optional

from torch import nn

from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.TensorDiagram import TensorDiagram


class HierarchicalAttentionLayer(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 use_bias: bool = True,
                 dropout: float = 0.0,
                 initialization: WeightInitialization = WeightInitialization.XAVIER_UNIFORM,
                 tensor_diagram: Optional[TensorDiagram] = None,
                 ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_bias = use_bias
