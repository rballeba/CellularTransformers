from torch import nn

from models.WeightInitialization import WeightInitialization


class PointCloudAttentionLayer(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 use_bias: bool = True,
                 dropout: float = 0.0,
                 initialization: WeightInitialization = WeightInitialization.XAVIER_UNIFORM,
                 ):
        super().__init__()
        # TODO: Acabar. Esto es si las dimensiones se han forgeteado
