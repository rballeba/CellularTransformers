from typing import Optional, Callable

import torch
from jaxtyping import Float
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GPSConv, MessagePassing, global_add_pool, global_mean_pool, global_max_pool

from datasets.DataTypes import SimplicialComplexData, CellComplexData
from models.BaseModel import BaseModel
from models.MLP import BottleneckMLP
from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.InputPreprocessing import InputPreprocessing, generate_input_preprocessing_layer
from models.graph.dropout_edges_torch_geometric import TorchGeometricEdgeDropout
from positional_encodings.PositionalEncodings import PositionalEncodingsType


class GPSTransformer(BaseModel):
    def __init__(self,
                 in_size: dict[int, int],
                 out_size,
                 hidden_size=80,
                 dim_positional_encoding=2,
                 num_layers=8,
                 num_heads=8,
                 dropout_gps=0.0,
                 dropout_final_mlp=0.0,
                 dropout_input_projections=0.0,
                 num_hidden_layers_last_mlp=2,
                 use_batch_norm=False,
                 input_preprocessing_type=InputPreprocessing.CONCATENATION_POSITIONAL_ENCODINGS,
                 gps_conv_layer: Optional[MessagePassing] = None,
                 gps_activation_fn: str | Callable = "relu",
                 positional_encoding_type: PositionalEncodingsType = PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVECTORS,
                 readout: str = "global_add_pool",
                 initialization: str = "xavier_uniform",
                 ):
        """
        Args:
            out_size:
            hidden_size:
            categorical_features_embedding_dim:
            dim_positional_encoding:
            num_layers:
            num_heads:
            dropout_gps:
            dropout_final_mlp:
            dropout_input_projections: If > 0, then edge_index should be distributed in such a way
            that, if the node (i,j) is at position t of the array, the node (j, i) should be at
            position t + edge_index.shape[1]//2..
            num_hidden_layers_last_mlp:
            use_batch_norm:
            input_preprocessing_type:
            gps_conv_layer:
            gps_activation_fn:
            positional_encoding_type:
            readout:
            initialization:
        """
        super().__init__()
        assert readout in ["global_add_pool", "global_mean_pool", "global_max_pool"]
        # Configuration parameters
        self.readout = readout
        self.num_hidden_layers_last_mlp = num_hidden_layers_last_mlp
        self.num_heads = num_heads
        # Input preparation layers
        self.pre_vertices = generate_input_preprocessing_layer(
            input_preprocessing_type=InputPreprocessing(input_preprocessing_type),
            dim_features=in_size[0],
            dim_positional_encoding=dim_positional_encoding,
            hidden_dim=hidden_size,
            initialization=WeightInitialization(initialization)
        )
        self.pre_edges = generate_input_preprocessing_layer(
            input_preprocessing_type=InputPreprocessing(input_preprocessing_type),
            dim_features=in_size[1],
            dim_positional_encoding=dim_positional_encoding,
            hidden_dim=hidden_size,
            initialization=WeightInitialization(initialization)
        )
        # We randomly flip the signs of the positional encodings during training as eigenvectors can have
        # two orientations (positive and negative). This way, we try to learn invariance to the sign.
        self.random_flip_positional_encoding = positional_encoding_type == PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVECTORS
        # Input dropout layers.
        self.dropout_vertices = nn.Dropout(dropout_input_projections)
        self.dropout_edges = TorchGeometricEdgeDropout(dropout_input_projections)
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            GPSConv(channels=hidden_size,
                    conv=gps_conv_layer,
                    heads=num_heads,
                    dropout=dropout_gps,
                    act=gps_activation_fn,
                    norm="batch_norm" if use_batch_norm else "layer_norm")
            for _ in range(num_layers)
        ])
        # Final predictors
        # We only assume that the cell has vertices, so we predict only from the vertices. If the cell has edges or
        # faces, this should be taken into account during optimization and forward propagation.
        self.predictor = BottleneckMLP(hidden_size, out_size, num_hidden_layers_last_mlp, dropout_final_mlp)
        self.out_size = out_size

    def apply_random_flip_sign_if_needed(self, pe):
        with torch.no_grad():
            if self.training and self.random_flip_positional_encoding:
                rand_sign_v = (2 * (torch.rand(pe.shape[0], 1, device=pe.device) > 0.5) - 1.0)
                pe = rand_sign_v * pe
        return pe

    def preprocess_vertex_features(self, x, pe):
        x = self.pre_vertices(x, pe)
        x = self.dropout_vertices(x)
        return x

    def preprocess_edge_features(self, edge_index, edge_attr):
        edge_attr = self.bond_encoder(edge_attr)
        _, edge_attr = self.dropout_edges(edge_index, edge_attr)
        return edge_attr

    def forward_cell_complex(self, x: CellComplexData) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Not implemented. GPSTransformer is not designed for cell complexes.")

    def forward_simplicial_complex(self, x: SimplicialComplexData) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Not implemented. GPSTransformer is not designed for simplicial complexes.")

    def forward_graph(self, data: Data) -> Float[torch.Tensor, "..."]:
        x, edge_index, edge_attr, batch, pe = data.x, data.edge_index, data.edge_attr, data.batch, data.pe
        # TODO: Maybe we want to add edge positional encodings
        pe = self.apply_random_flip_sign_if_needed(pe)
        x = self.preprocess_vertex_features(x, pe)
        edge_attr = self.preprocess_edge_features(edge_index, edge_attr)
        for layer in self.transformer_layers:
            # TODO: The implementation of GPS in PyTorch geometric is incomplete, as it does not accept
            #  structural encodings.
            x = layer(x, edge_index, batch, edge_attr=edge_attr)
        # Perform predictions
        if self.readout == "global_add_pool":
            x = self.predictor(x)
            h_vertices_pooled = global_add_pool(x, batch) / self.num_heads
            return h_vertices_pooled
        elif self.readout == "global_mean_pool":
            x = self.predictor(x)
            h_vertices_pooled = global_mean_pool(x, batch)
            return h_vertices_pooled
        elif self.readout == "global_max_pool":
            x = self.predictor(x)
            h_vertices_pooled = global_max_pool(x, batch)
            return h_vertices_pooled
        else:
            raise NotImplementedError("Readout not implemented.")

    @property
    def label_length(self) -> int:
        return self.out_size

    def get_neighborhood_matrices_used(self) -> list[torch.Tensor]:
        return None
