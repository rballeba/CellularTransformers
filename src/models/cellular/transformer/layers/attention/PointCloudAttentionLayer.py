import torch
from dgl.sparse import SparseMatrix
from jaxtyping import Float
from torch import nn

from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.TensorDiagram import Interaction
from models.cellular.transformer.layers.attention.MaskType import MaskType
from models.cellular.transformer.layers.attention.PairwiseAttentionLayer import PairwiseAttentionLayer


class PointCloudAttentionLayer(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 use_bias: bool = True,
                 dropout: float = 0.0,
                 initialization: WeightInitialization = WeightInitialization.XAVIER_UNIFORM,
                 transformer_mlp_embedding_dim_multiplier: int = 2,
                 attention_mask_type: MaskType = MaskType.NO_MASK,
                 ):
        super().__init__()
        # Parameters of the layer
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_bias = use_bias
        # Normalization layer.
        self.layer_norm = nn.LayerNorm(hidden_size)
        # Attention layer
        self.attention_layer = PairwiseAttentionLayer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            attention_dropout=dropout,
            activation_dropout=dropout,
            mlp_embedding_dim_multiplier=transformer_mlp_embedding_dim_multiplier,
            initialization=initialization,
            use_bias=use_bias,
            attention_mask_type=attention_mask_type
        )

    def forward(self, x: Float[torch.Tensor, "..."],
                batch_mask: SparseMatrix,
                attention_mask: SparseMatrix):
        # First, we get normalized signals for the concatenation of signals x.
        normalized_x = self.layer_norm(x)
        # Then, we apply the attention layer.
        return self.attention_layer(h_target=x,
                                    h_source_normalized=normalized_x,
                                    h_target_normalized=normalized_x,
                                    batch_mask=batch_mask,
                                    attention_mask=attention_mask)

    @staticmethod
    def get_joint_batch_and_attention_matrices(batch_masks: dict[Interaction, SparseMatrix],
                                               attention_masks: dict[Interaction, SparseMatrix]) \
            -> tuple[SparseMatrix, SparseMatrix]:
        pass # TODO: Implement

    @staticmethod
    def get_joint_signals(x: dict[int, Float[torch.Tensor, "..."]]) -> Float[torch.Tensor, "..."]:
        pass # TODO: Implement

    @staticmethod
    def disentangle_signals(x: Float[torch.Tensor, "..."]) -> dict[int, Float[torch.Tensor, "..."]]:
        pass # TODO: Implement
