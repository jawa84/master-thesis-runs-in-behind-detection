"""Spatio-temporal graph transformer for the classification of runs in behind.

Input per segment (build_graphs.py): a sequence of graphs with 23 nodes (runner, teammates, opponents, ball). Each
block attends spatially, across the nodes of one time step with a bias from the pairwise relations (relative
position, distance, relative velocity), and temporally, across the time steps of one node.
The prediction combines the sequence of the runner with a summary of the whole scene during the segment, and
optionally the tabular features of the segment (tabular_features > 0). The self-supervised pretraining
(pretrain.py) uses encode(): it hides the positions of the later steps (mask_token) and forecasts them from the
node states.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

RUNNER_NODE = 0
IN_RUN_STEP_FEATURE = 3  # index of "in_run" in build_graphs.STEP_FEATURES


def pairwise_relations(nodes):
    """(B, T, N, N, 5): dx, dy, distance, dvx, dvy between every pair of nodes."""
    position, velocity = nodes[..., 0:2], nodes[..., 2:4]
    d_position = position.unsqueeze(-2) - position.unsqueeze(-3)
    d_velocity = velocity.unsqueeze(-2) - velocity.unsqueeze(-3)
    distance = d_position.norm(dim=-1, keepdim=True)
    return torch.cat([d_position, distance, d_velocity], dim=-1)


def masked_attention_bias(bias, key_mask):
    """Adds -inf for missing keys; rows without any valid key attend to everything (their output is not used)."""
    blocked = ~key_mask
    blocked = blocked & key_mask.any(dim=-1, keepdim=True)
    return bias.masked_fill(blocked.unsqueeze(-2).unsqueeze(-2), float("-inf"))


class Block(nn.Module):
    """Spatial attention, temporal attention and feed-forward layer, each with a residual connection."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.spatial_norm = nn.LayerNorm(dim)
        self.spatial_qkv = nn.Linear(dim, 3 * dim)
        self.spatial_out = nn.Linear(dim, dim)
        self.temporal_norm = nn.LayerNorm(dim)
        self.temporal_qkv = nn.Linear(dim, 3 * dim)
        self.temporal_out = nn.Linear(dim, dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def _attend(self, x, qkv, out, bias):
        """Multi-head attention with an additive bias."""
        batch, length, dim = x.shape
        q, k, v = qkv(x).view(batch, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return out(attended.transpose(1, 2).reshape(batch, length, dim))

    def forward(self, h, edge_bias, node_mask, time_mask):
        batch, steps, nodes, dim = h.shape
        # Spatial: one graph per (segment, step).
        spatial_bias = masked_attention_bias(
            edge_bias.reshape(batch * steps, self.heads, nodes, nodes), node_mask.reshape(batch * steps, nodes)
        )
        x = self.spatial_norm(h).reshape(batch * steps, nodes, dim)
        attended = self._attend(x, self.spatial_qkv, self.spatial_out, spatial_bias)
        h = h + self.dropout(attended.view(batch, steps, nodes, dim))
        # Temporal: one sequence per (segment, node).
        mask = time_mask.permute(0, 2, 1).reshape(batch * nodes, steps)
        temporal_bias = masked_attention_bias(h.new_zeros(batch * nodes, 1, steps, steps), mask)
        x = self.temporal_norm(h).permute(0, 2, 1, 3).reshape(batch * nodes, steps, dim)
        attended = self._attend(x, self.temporal_qkv, self.temporal_out, temporal_bias)
        h = h + self.dropout(attended.view(batch, nodes, steps, dim).permute(0, 2, 1, 3))
        return h + self.dropout(self.ff(self.ff_norm(h)))


class RunGraphTransformer(nn.Module):
    """Graph transformer that scores one segment."""

    def __init__(
        self, node_features, step_features, max_steps, dim=64, heads=4, layers=3, dropout=0.1, tabular_features=0
    ):
        super().__init__()
        self.heads = heads
        self.layers = layers
        self.embed = nn.Linear(node_features + step_features, dim)
        self.time_embedding = nn.Parameter(torch.zeros(1, max_steps, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(dim))  # marks the hidden positions in the pretraining
        self.edge_mlp = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, heads * layers))
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.time_pool = nn.Linear(dim, 1)
        self.tabular = None
        if tabular_features:
            self.tabular = nn.Sequential(
                nn.Linear(tabular_features, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
            )
        head_inputs = (4 if tabular_features else 3) * dim
        self.head = nn.Sequential(nn.Linear(head_inputs, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def encode(self, nodes, steps, node_mask, step_mask, hidden=None):
        """Node states (B, T, N, dim).

        Args:
            nodes: Node features (B, T, N, F).
            steps: Step features (B, T, S).
            node_mask: Node has data (B, T, N).
            step_mask: Step exists (B, T).
            hidden: Optional (B, T, N) mask of the nodes whose positions and velocities are removed, for the
                pretraining.
        """
        batch, length, n_nodes, _ = nodes.shape
        node_mask = node_mask & step_mask.unsqueeze(-1)
        relations = None
        if hidden is not None:
            visible = (~hidden).unsqueeze(-1).to(nodes.dtype)
            nodes = torch.cat([nodes[..., :4] * visible, nodes[..., 4:]], dim=-1)
            relations = pairwise_relations(nodes) * (visible.unsqueeze(-2) * visible.unsqueeze(-3))
        step_context = steps.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        h = self.embed(torch.cat([nodes, step_context], dim=-1)) + self.time_embedding[:, :length]
        if hidden is not None:
            h = h + hidden.unsqueeze(-1).to(h.dtype) * self.mask_token

        # One bias per layer and head from the pairwise relations, computed once.
        edge_bias = self.edge_mlp(pairwise_relations(nodes) if relations is None else relations)  # (B, T, N, N, H*L)
        edge_bias = edge_bias.view(batch, length, n_nodes, n_nodes, self.layers, self.heads)
        edge_bias = edge_bias.permute(4, 0, 1, 5, 2, 3)  # (layers, B, T, heads, N, N)
        for block, bias in zip(self.blocks, edge_bias):
            h = block(h, bias.to(h.dtype), node_mask, node_mask)
        return self.norm(h)

    def forward(self, nodes, steps, node_mask, step_mask, tabular=None):
        """Logit per segment (B,)."""
        batch = nodes.shape[0]
        h = self.encode(nodes, steps, node_mask, step_mask)
        node_mask = node_mask & step_mask.unsqueeze(-1)

        # Runner: attention pooling over the steps with data.
        runner = h[:, :, RUNNER_NODE]
        weights = self.time_pool(runner).squeeze(-1).masked_fill(~node_mask[:, :, RUNNER_NODE], float("-inf"))
        runner_pooled = (weights.softmax(dim=1).unsqueeze(-1) * runner).sum(dim=1)
        runner_in_run = self._masked_mean(runner, node_mask[:, :, RUNNER_NODE] & (steps[..., IN_RUN_STEP_FEATURE] > 0))
        # Scene: mean over all present nodes during the segment.
        scene_mask = node_mask & (steps[..., IN_RUN_STEP_FEATURE] > 0).unsqueeze(-1)
        scene = self._masked_mean(h.reshape(batch, -1, h.shape[-1]), scene_mask.reshape(batch, -1))
        summary = [runner_pooled, runner_in_run, scene]
        if self.tabular is not None:
            summary.append(self.tabular(tabular))
        return self.head(torch.cat(summary, dim=-1)).squeeze(-1)

    @staticmethod
    def _masked_mean(x, mask):
        """Mean over dimension 1 of the masked entries."""
        mask = mask.unsqueeze(-1).to(x.dtype)
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
