import torch
from jaxtyping import Float
from torch_geometric.data import Data

from datasets.BaseDataset import DataModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from models.BaseModel import BaseModel


class CellularTransformer(BaseModel):
    def __init__(self,
                 input_sizes: list[int],
                 positional_encodings_dims: list[int],
                 out_sizes: list[int],
                 num_layers: int = 8,
                 hidden_size: int = 80,
                 num_heads: int = 8,
                 dropout_attention: float = 0.0,
                 dropout_final_mlp: float = 0.0,
                 dropout_input_projections: float = 0.0,
                 num_hidden_layers_last_mlp: int = 2,
                 bias: bool = True,
                 initialization: str = "xavier_uniform",
                 input_preprocessing_type: str
                 ):
        super().__init__(dataset_modality=DataModality.CELL_COMPLEX)

    def forward_cell_complex(self, x: CellComplexData) -> Float[torch.Tensor, "..."]:
        pass

    def forward_simplicial_complex(self, x: SimplicialComplexData) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Simplicial complexes cannot be used as input for the cellular transformer.")

    def forward_graph(self, x: Data) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Pytorch_geometric graphs cannot be used as input for the cellular transformer.")
