import torch.nn
from torch import nn
from torch_geometric.data import Data

from datasets.DataTypes import CellComplexData


class GCBEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 8):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding_layer = torch.nn.Embedding(5, self.embedding_dim, padding_idx=None)
        torch.nn.init.xavier_uniform_(self.embedding_layer.weight.data)

    def forward(self, x: CellComplexData):
        signals_processed = {}
        node_features = self.embedding_layer(x.signals[0].squeeze(1))
        signals_processed[0] = node_features
        if 1 in x.signals:
            first_edge_feature = self.embedding_layer(x.signals[1][:, 0])
            second_edge_feature = self.embedding_layer(x.signals[1][:, 1])
            signals_processed[1] = torch.cat([first_edge_feature, second_edge_feature], dim=1)
        if 2 in x.signals:
            signals_processed[2] = x.signals[2]
        x.signals = signals_processed
        return x


class GCBEncoderGraph(nn.Module):
    def __init__(self, embedding_dim: int = 5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding_layer = torch.nn.Embedding(5, self.embedding_dim, padding_idx=None)
        torch.nn.init.xavier_uniform_(self.embedding_layer.weight.data)

    def forward(self, data: Data):
        node_features = self.embedding_layer(data.x.squeeze(1))
        x_updated = node_features
        first_edge_feature = self.embedding_layer(data.edge_attr[:, 0])
        second_edge_feature = self.embedding_layer(data.edge_attr[:, 1])
        edge_attr_updated = torch.cat([first_edge_feature, second_edge_feature], dim=1)
        data.x = x_updated
        data.edge_attr = edge_attr_updated
        return data
