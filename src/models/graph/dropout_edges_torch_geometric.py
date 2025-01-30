import torch
import torch.nn.functional as F


class TorchGeometricEdgeDropout(torch.nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, edge_index, edge_attr):
        if self.training and self.p > 0:
            num_edges = edge_index.size(1)
            half_edges = num_edges // 2
            mask = torch.ones(half_edges, 1, device=edge_attr.device)
            mask = F.dropout(mask, p=self.p, training=self.training)
            # Duplicate the mask for both directions
            mask = torch.cat([mask, mask], dim=0).squeeze()
            edge_attr = edge_attr[mask.bool()]
        return edge_index, edge_attr
