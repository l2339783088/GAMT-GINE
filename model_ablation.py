import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool


class GaussianSmearing(nn.Module):
    def __init__(self, start=0.0, stop=5.0, num_gaussians=32):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / ((stop - start) / (num_gaussians - 1)) ** 2
        self.register_buffer('offset', offset)

    def forward(self, dist):
        return torch.exp(self.coeff * torch.pow(dist.view(-1, 1) - self.offset.view(1, -1), 2))


class GNN_NoRBF(nn.Module):
    def __init__(self, node_in_dim=17, hidden_dim=128):
        super().__init__()
        self.node_emb = nn.Linear(node_in_dim, hidden_dim)
        self.edge_emb = nn.Linear(1, hidden_dim)

        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
            ), edge_dim=hidden_dim) for _ in range(4)
        ])
        self.fc_shared = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.2))
        self.fc_affinity = nn.Linear(hidden_dim, 1)
        self.fc_aux = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = self.node_emb(x)
        e = self.edge_emb(edge_attr.view(-1, 1))

        for conv in self.convs: h = h + conv(h, edge_index, e)
        hg = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)
        h_out = self.fc_shared(hg)
        return self.fc_affinity(h_out), self.fc_aux(h_out)


class GNN_WithBN(nn.Module):
    def __init__(self, node_in_dim=17, hidden_dim=128, num_rbf=32):
        super().__init__()
        self.node_emb = nn.Linear(node_in_dim, hidden_dim)
        self.rbf_expand = GaussianSmearing(num_gaussians=num_rbf)
        self.edge_emb = nn.Linear(num_rbf, hidden_dim)

        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim)
            ), edge_dim=hidden_dim) for _ in range(4)
        ])
        self.fc_shared = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.2))
        self.fc_affinity = nn.Linear(hidden_dim, 1)
        self.fc_aux = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = self.node_emb(x)
        e = self.edge_emb(self.rbf_expand(edge_attr))
        for conv in self.convs: h = h + conv(h, edge_index, e)
        hg = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)
        h_out = self.fc_shared(hg)
        return self.fc_affinity(h_out), self.fc_aux(h_out)
