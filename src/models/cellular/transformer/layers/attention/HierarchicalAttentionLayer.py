from typing import Optional

from torch import nn

from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.TensorDiagram import TensorDiagram
from models.cellular.transformer.layers.attention.MaskType import MaskType


class PairwiseAttentionLayer(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 attention_dropout: float = 0.0,
                 activation_dropout: float = 0.0,
                 mlp_embedding_dim_multiplier: int = 2,
                 initialization: WeightInitialization = WeightInitialization.XAVIER_UNIFORM,
                 use_bias: bool = True,
                 mask_type: MaskType = MaskType.NO_MASK,
                 ):
        super().__init__()
        # Dropouts
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        # Normalization layer
        self.layer_norm = nn.LayerNorm(hidden_size)
        # MultiHead Attention
        # TODO: Continue from here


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
