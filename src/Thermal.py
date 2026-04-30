import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class HeatTransferLayer(MessagePassing):
    def __init__(self, node_in_channels, edge_in_channels, out_channels):
        super(HeatTransferLayer, self).__init__(aggr='mean')

        self.message_mlp = nn.Sequential(
            nn.Linear(2 * node_in_channels + edge_in_channels, 64),
            nn.SiLU(),
            nn.Linear(64, out_channels)
        )

        self.update_mlp = nn.Sequential(
            nn.Linear(node_in_channels + out_channels, 64),
            nn.SiLU(),
            nn.Linear(64, out_channels)
        )

        self.layer_norm = nn.LayerNorm(out_channels)

    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.layer_norm(x + out)  # residual connection + LayerNorm

    def message(self, x_i, x_j, edge_attr):
        if edge_attr is None:
            temp = torch.cat([x_i, x_j], dim=1)
        else:
            temp = torch.cat([x_i, x_j, edge_attr], dim=1)
        return self.message_mlp(temp)

    def update(self, aggr_out, x):
        temp = torch.cat([x, aggr_out], dim=1)
        return self.update_mlp(temp)


class ThermalSurrogateGNN(nn.Module):
    def __init__(self, node_features=4, edge_features=4, hidden_dim=64):
        super(ThermalSurrogateGNN, self).__init__()
        num_layers = 6

        self.encoder = nn.Linear(node_features, hidden_dim)

        self.mp_layers = nn.ModuleList([
            HeatTransferLayer(hidden_dim, edge_features, hidden_dim)
            for _ in range(num_layers)
        ])

        self.decoder = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = self.encoder(x)
        for layer in self.mp_layers:
            x = layer(x, edge_index, edge_attr)
        x = self.decoder(x)
        return x
