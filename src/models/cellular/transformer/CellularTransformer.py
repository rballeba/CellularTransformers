import itertools
from typing import Optional

import torch
from jaxtyping import Float
from torch import nn
from torch_geometric.data import Data

from datasets.BaseDataset import DataModality
from datasets.DataTypes import SimplicialComplexData, CellComplexData
from datasets.positional_encodings.PositionalEncodings import PositionalEncodingsType
from models.BaseModel import BaseModel
from models.WeightInitialization import WeightInitialization
from models.cellular.transformer.InputPreprocessing import InputPreprocessing, generate_input_preprocessing_layer
from models.cellular.transformer.Readout import Readout
from models.cellular.transformer.TensorDiagram import TensorDiagram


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
        # Configuring the attention type. Here, we decide if we drop the hierarchical structure of the cellular complex
        # to perform attention.
        self.forget_dimensions = forget_dimensions
        if self.forget_dimensions and layer_tensor_diagrams is not None:
            raise ValueError("If forget_dimensions is True, layer_tensor_diagrams must be None.")
        if self.forget_dimensions:
            self.layer_tensor_diagrams = None
        else:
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
        # TODO: here -> add the transformer layers. Recuerda. Hay CellularPointCloudAttentionLayer para el caso en el
        # que se olviden las dimensiones y CellularTransformerLayer donde no olvidamos nada.

    def forward_cell_complex(self, x: CellComplexData) -> Float[torch.Tensor, "..."]:
        pass

    def forward_simplicial_complex(self, x: SimplicialComplexData) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Simplicial complexes cannot be used as input for the cellular transformer.")

    def forward_graph(self, x: Data) -> Float[torch.Tensor, "..."]:
        raise NotImplementedError("Pytorch_geometric graphs cannot be used as input for the cellular transformer.")
