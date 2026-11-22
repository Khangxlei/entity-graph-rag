import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.nn.aggr import LSTMAggregation


class GraphSAGEModel(torch.nn.Module):
    """Two-layer GraphSAGE classifier used to flag malicious retrieved documents."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, agg: str):
        super().__init__()
        if agg == "lstm":
            aggr1 = LSTMAggregation(in_channels=in_channels, out_channels=in_channels)
            aggr2 = LSTMAggregation(in_channels=hidden_channels, out_channels=hidden_channels)
            self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr1)
            self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=aggr2)
        else:
            self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=agg)
            self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=agg)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x
