import itertools
from typing import Optional

import torch
from dgl.sparse import SparseMatrix
from jaxtyping import Float
from torch import nn
from torch_geometric.data import Data

from datasets.BaseDataset import DataModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.positional_encodings.PositionalEncodings import PositionalEncodingsType
from models.BaseModel import BaseModel
from models.MLP import BottleneckMLP
from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.InputPreprocessing import InputPreprocessing, generate_input_preprocessing_layer
from models.cellular.transformer.Readout import Readout
from models.cellular.transformer.TensorDiagram import TensorDiagram, Interaction
from models.cellular.transformer.layers.attention.HierarchicalAttentionLayer import HierarchicalAttentionLayer
from models.cellular.transformer.layers.attention.PointCloudAttentionLayer import PointCloudAttentionLayer


# TODO: Make a builder that creates the transformer from the model config

def _get_layer_tensor_diagrams(tensor_diagram_input: Optional[list[TensorDiagram, ...] | TensorDiagram],
                               input_sizes: dict[int, int],
                               number_of_layers: int) -> list[TensorDiagram, ...]:
    if tensor_diagram_input is None:
        # In case tensor diagram(s) is (are) not provided, we use a fully connected tensor diagram.
        # First we get all the pairs of keys in the input sizes
        keys = list(input_sizes.keys())
        # Then, the tensor diagram string contains all possible interactions, that is equivalent to the interactions
        # given by the cartesian product of the keys with themselves.
        tensor_diag_str = ','.join([f'{in_dim}->{out_dim}' for in_dim, out_dim in itertools.product(keys, keys)])
        tensor_diagram = TensorDiagram(tensor_diag_str)
        tensor_diagram_input = [tensor_diagram for _ in range(number_of_layers)]
    else:
        if not isinstance(tensor_diagram_input, list):
            # If only one tensor diagram is provided, we repeat it for all layers.
            tensor_diagram_input = [tensor_diagram_input for _ in range(number_of_layers)]

    assert len(tensor_diagram_input) == number_of_layers, ("The number of tensor diagrams must be equal "
                                                           "to the number of layers.")
    return tensor_diagram_input


def _get_input_preprocessing_layers(input_preprocessing_type: dict[int, InputPreprocessing] | InputPreprocessing,
                                    input_sizes: dict[int, int],
                                    positional_encodings_dims: dict[int, int],
                                    hidden_size: int,
                                    initialization: WeightInitialization
                                    ) -> nn.ModuleList:
    if isinstance(input_preprocessing_type, dict):
        assert set(input_preprocessing_type.keys()) == set(input_sizes.keys()), (
            "The keys of the input preprocessing type dictionary must be the same as the keys of the input sizes"
            " dictionary."
        )
    else:
        input_preprocessing_type = [input_preprocessing_type for _ in input_sizes]
    input_preprocessing_layers = nn.ModuleList([
        generate_input_preprocessing_layer(input_preprocessing_type=input_preprocessing_type[dim],
                                           dim_features=input_sizes[dim],
                                           dim_positional_encoding=positional_encodings_dims[dim],
                                           hidden_dim=hidden_size,
                                           initialization=initialization)
        for dim in input_sizes
    ])
    return input_preprocessing_layers


class CellularTransformer(BaseModel):
    def __init__(self,
                 input_sizes: dict[int, int],
                 positional_encodings_dims: dict[int, int],
                 out_sizes: dict[int, int],
                 num_layers: int = 8,
                 hidden_size: int = 80,
                 num_heads: int = 8,
                 dropout_attention: float = 0.0,
                 dropout_final_mlp: float = 0.0,
                 dropout_input_projections: float = 0.0,
                 num_hidden_layers_last_mlp: int = 2,
                 use_bias: bool = True,
                 initialization: WeightInitialization = WeightInitialization.XAVIER_UNIFORM,
                 input_preprocessing_type: dict[int, InputPreprocessing] | InputPreprocessing =
                 InputPreprocessing.CONCATENATION_POSITIONAL_ENCODINGS,
                 layer_tensor_diagrams: Optional[list[TensorDiagram, ...] | TensorDiagram] = None,
                 forget_dimensions: bool = False,  # If True, layer_tensor_diagrams must be None and attention
                 # is performed with cells as points in a point cloud, forgetting the dimensions.
                 positional_encoding_type: PositionalEncodingsType =
                 PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS,
                 readout: Readout = Readout.GLOBAL_ADD_POOLING,
                 ):
        super().__init__(dataset_modality=DataModality.CELL_COMPLEX)
        self.readout = readout
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.positional_encoding_type = positional_encoding_type
        self.input_preprocessing_type = input_preprocessing_type
        self.dropout_attention = dropout_attention
        self.use_bias = use_bias
        # Configuring the attention type. Here, we decide if we drop the hierarchical structure of the cellular complex
        # to perform attention.
        self.forget_dimensions = forget_dimensions
        if self.forget_dimensions and layer_tensor_diagrams is not None:
            raise ValueError("If forget_dimensions is True, layer_tensor_diagrams must be None.")
        if self.forget_dimensions:
            layer_tensor_diagrams = None  # We use a fully connected tensor diagram, that is generated when
            # layer tensor diagrams is None.
        self.layer_tensor_diagrams = _get_layer_tensor_diagrams(layer_tensor_diagrams, input_sizes, num_layers)
        # Input preprocessing layers
        self.preproc_layers = _get_input_preprocessing_layers(input_preprocessing_type, input_sizes,
                                                              positional_encodings_dims, hidden_size, initialization)
        # If the positional encodings are of eigenvector type, we randomly flip the sign of the positional encodings
        # each time we forward pass the input with the objective of learning invariance to the sign of the eigenvectors.
        self.flip_sign_pe = (positional_encoding_type
                             in [PositionalEncodingsType.HODGE_LAPLACIAN_EIGENVECTORS,
                                 PositionalEncodingsType.BARYCENTRIC_SUBDIVISION_GRAPH_EIGENVECTORS])
        self.input_dropout_layers = nn.ModuleList([nn.Dropout(dropout_input_projections) for _ in input_sizes.keys()])
        # Attention layers
        self.attention_layers = self.get_attention_layers()
        # Final MLP block
        self.predictor = BottleneckMLP(in_features=hidden_size,
                                       out_features=out_sizes,
                                       num_hidden_layers=num_hidden_layers_last_mlp,
                                       dropout=dropout_final_mlp)
        # TODO: Add Readout

    def get_attention_layers(self) -> nn.ModuleList:
        """
        Returns the attention layers of the transformer. If forget_dimensions is True, the attention is performed
        considering the cells as points in a point cloud, forgetting the dimensions. If forget_dimensions is False,
        the attention is performed considering the hierarchical structure of the cellular complex.
        These two mechanisms are implemented by the attention layers PointCloudAttentionLayer and
        HierarchicalAttentionLayer, respectively.
        :return: ModuleList containing self.num_layers attention layers of the requested type according to
        self.forget_dimensions.
        """
        if self.forget_dimensions:
            return nn.ModuleList([
                PointCloudAttentionLayer(hidden_size=self.hidden_size,
                                         num_heads=self.num_heads,
                                         use_bias=self.use_bias,
                                         dropout=self.dropout_attention,
                                         initialization=self.initialization)
                for _ in range(self.num_layers)
            ])
        else:
            return nn.ModuleList([
                HierarchicalAttentionLayer(hidden_size=self.hidden_size,
                                           num_heads=self.num_heads,
                                           use_bias=self.use_bias,
                                           dropout=self.dropout_attention,
                                           initialization=self.initialization,
                                           tensor_diagram=self.layer_tensor_diagrams[layer_idx])
                for layer_idx in range(self.num_layers)
            ])

    def apply_random_sign_flip_if_needed(self, positional_encodings: dict[int, Float[torch.Tensor, "..."]]) \
            -> dict[int, Float[torch.Tensor, "..."]]:
        with torch.no_grad():
            if self.training and self.flip_sign_pe:
                # We apply a random flip of the sign of the positional encodings only if we are training AND it is
                # needed by the nature of the positional encodings. This is indicated by the variable self.flip_sign_pe.
                updated_positional_encodings = dict()
                for dim in positional_encodings:
                    pe_dim = positional_encodings[dim]
                    rand_sign = 2 * (torch.rand(pe_dim.shape[0], 1, device=pe_dim.device) > 0.5).float() - 1.0
                    pe_dim_updated = rand_sign * pe_dim
                    updated_positional_encodings[dim] = pe_dim_updated
                return updated_positional_encodings
            else:
                return positional_encodings

    def get_attention_matrices(self, x: CellComplexData) -> dict[Interaction, SparseMatrix]:
        # TODO
        pass

    def get_batch_matrices(self, x: CellComplexData) -> dict[Interaction, SparseMatrix]:
        # TODO
        pass

    def forward_point_cloud_attention(self, h: dict[int, Float[torch.Tensor, "..."]],
                                      batch_matrices: dict[Interaction, SparseMatrix],
                                      attention_matrices: dict[Interaction, SparseMatrix]) \
            -> dict[int, Float[torch.Tensor, "..."]]:
        (h_joint,
         joint_batch_matrix,
         joint_attention_matrix) = PointCloudAttentionLayer.get_joint_signals_and_batch_and_attention_matrices(
            x=h, batch_masks=batch_matrices, attention_masks=attention_matrices)
        for layer_idx in range(self.num_layers):
            h_joint = self.attention_layers[layer_idx](h_joint, joint_batch_matrix, joint_attention_matrix)
        h_updated = PointCloudAttentionLayer.disentangle_signals(reference_disentangled_x=h,
                                                                 x=h_joint)
        return h_updated

    def forward_hierarchical_attention(self, h: dict[int, Float[torch.Tensor, "..."]],
                                       batch_matrices: dict[Interaction, SparseMatrix],
                                       attention_matrices: dict[Interaction, SparseMatrix]) \
            -> dict[int, Float[torch.Tensor, "..."]]:
        for layer_idx in range(self.num_layers):
            h = self.attention_layers[layer_idx](h, batch_matrices, attention_matrices)
        return h

    def forward_cell_complex(self, x: CellComplexData) -> Float[torch.Tensor, "..."]:
        # h will contain the updated signals at each step.
        h = dict()
        # First we get the positional encodings and apply a random flip of the sign if needed.
        if self.input_preprocessing_type == InputPreprocessing.NO_POSITIONAL_ENCODINGS:
            positional_encodings = None
        else:
            positional_encodings = x.other_features["positional_encodings"]
            positional_encodings = self.apply_random_sign_flip_if_needed(positional_encodings)
        # Get attention matrices
        attention_matrices = self.get_attention_matrices(x)
        # Get batch matrices
        batch_matrices = self.get_batch_matrices(x)
        # TODO: Implement the computation of the attention matrices and batch matrices
        # Apply input preprocessing
        for dim in x.signals:
            pe_dim = None if self.input_preprocessing_type == InputPreprocessing.NO_POSITIONAL_ENCODINGS else \
                positional_encodings[dim]
            h[dim] = self.preproc_layers[dim](x.signals[dim], pe_dim)
            h[dim] = self.input_dropout_layers[dim](x.signals[dim])
        # Apply the attention layers.
        if self.forget_dimensions:
            h = self.forward_point_cloud_attention(h, batch_matrices, attention_matrices)
        else:
            h = self.forward_hierarchical_attention(h, batch_matrices, attention_matrices)
        # Perform predictions and readout
        pass

    def forward_simplicial_complex(self, x: SimplicialComplexData) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Simplicial complexes cannot be used as input for the cellular transformer.")

    def forward_graph(self, x: Data) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Pytorch_geometric graphs cannot be used as input for the cellular transformer.")
