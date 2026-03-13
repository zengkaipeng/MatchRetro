import torch
import torch_geometric

from torch.nn import Parameter, Dropout
import torch.nn.functional as F
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import softmax as sp_softmax
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear


class ChiralAwareGATConv(MessagePassing):
    def __init__(
        self, in_channels, out_channels, heads, edge_dim,
        negative_slope=0.2, dropout=0, local_pe=False, **kwargs
    ):
        super(ChiralAwareGATConv, self).__init__(node_dim=0, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.with_local_pe = local_pe
        self.negative_slope = negative_slope
        self.drop_fn = Dropout(dropout)
        self.total_out_channels = heads * out_channels

        self.lin_l = Linear(
            in_channels, self.total_out_channels,
            bias=False, weight_initializer='glorot'
        )
        self.lin_r = Linear(
            in_channels, self.total_out_channels,
            bias=True, weight_initializer='glorot'
        )
        self.lin_edge = Linear(
            edge_dim, self.total_out_channels,
            bias=True, weight_initializer='glorot'
        )
        self.lin_res = Linear(
            in_channels, self.total_out_channels,
            bias=False, weight_initializer='glorot'
        )
        self.lin_e2 = Linear(
            edge_dim, self.total_out_channels,
            bias=True, weight_initializer='glorot'
        )

        self.attn = Parameter(torch.empty(1, heads, out_channels))
        self.bias = Parameter(torch.empty(1, heads, out_channels))
        self.bias_src = Parameter(torch.empty(1, heads, out_channels))
        self.gate_w = Parameter(torch.empty(1, heads, out_channels))
        self.gate_bias = Parameter(torch.empty(1, heads))
        self.self_edge = Parameter(torch.empty(1, edge_dim))
        if self.with_local_pe:
            self.self_pe = Parameter(torch.empty(1, in_channels))
        self.reset_parameters()

    def reset_parameters(self):
        super(ChiralAwareGATConv, self).reset_parameters()
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        self.lin_edge.reset_parameters()
        self.lin_res.reset_parameters()

        glorot(self.attn)
        glorot(self.self_edge)
        glorot(self.gate_w)
        if self.with_local_pe:
            glorot(self.self_pe)
        zeros(self.bias_src)
        zeros(self.bias)

    def forward(
        self, x, edge_index, edge_attr, pe=None,
        return_attention_weights=False
    ):
        H, C, num_nodes = self.heads, self.out_channels, x.shape[0]

        # add self loop

        self_edges = torch.Tensor([(i, i) for i in range(num_nodes)])
        self_edges = self_edges.T.to(edge_index)

        edge_index = torch.cat([edge_index, self_edges], dim=1)
        real_edge_attr = torch.cat([
            edge_attr, self.self_edge.repeat(num_nodes, 1)
        ], dim=0)

        if self.with_local_pe:
            assert pe is not None, "Require local pe as input"
            real_pe = torch.cat([pe, self.self_pe.repeat(num_nodes, 1)], dim=0)
        else:
            real_pe = None

        # calc res

        res = self.lin_res(x).view(-1, H, C)
        x_l = self.lin_l(x).view(-1, H, C)
        x_r = self.lin_r(x).view(-1, H, C)
        u_e = self.lin_edge(real_edge_attr).view(-1, H, C)
        v_e = self.lin_e2(real_edge_attr).view(-1, H, C)
        u_pe = None if real_pe is None else self.lin_l(real_pe).view(-1, H, C)

        alpha = self.edge_updater(
            edge_index, x=(x_l, x_r), edge_attr=u_e, pe=u_pe
        )
        out = self.propagate(
            edge_index, x=(x_l, x_r), edge_attr=v_e, pe=u_pe, alpha=alpha
        )
        out = (out + res + self.bias).view(num_nodes, -1)

        if return_attention_weights:
            return out, (edge_index, alpha)
        else:
            return out

    def edge_update(self, x_i, x_j, edge_attr, pe, index, ptr, dim_size):
        x = x_i + x_j + self.bias_src + edge_attr + (0 if pe is None else pe)
        alpha = (self.attn * F.leaky_relu(x, self.negative_slope)).sum(dim=-1)
        alpha = self.drop_fn(sp_softmax(alpha, index, ptr, dim_size))
        return alpha

    def message(self, x_j, alpha, pe, edge_attr):
        v_j = x_j + (0 if pe is None else pe) + self.bias_src
        gating = ((v_j + edge_attr) * self.gate_w).sum(dim=-1)
        gating = torch.sigmoid(gating + self.gate_bias)
        v_j = torch.einsum('nh,nhc->nhc', 1 - gating, v_j) + \
            torch.einsum('nh,nhc->nhc', gating, edge_attr)
        return torch.einsum('nh,nhc->nhc', alpha, v_j)
