"""Staff-supplied HAN for the same message edges used by meta-path R-GCN."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import HANConv

from part1.support.metapaths import MetapathConfig
from part1.support.walk_graph import WalkGraph


class _ChunkedHANConv(HANConv):
    """Split only neighbor aggregation. PyG still computes semantic attention globally."""

    def propagate(self, edge_index, x, alpha):
        """Process complete receiver neighborhoods one group at a time."""
        propagate = super().propagate
        limit = 500_000
        if edge_index.size(1) <= limit:
            return propagate(edge_index, x=x, alpha=alpha)

        # Edges are sorted by receiver. Move each cut to the start of its
        # neighborhood so PyG's softmax still sees every incoming message.
        receivers = edge_index[1]
        cuts = receivers[limit::limit].unique_consecutive()
        stops = torch.searchsorted(receivers, cuts)

        def aggregate_chunk(edges, first, last):
            local = torch.stack((edges[0], edges[1] - first))
            return propagate(local, x=(x[0], x[1][first:last]),
                             alpha=(alpha[0], alpha[1][first:last]))

        parts = []
        start = first = 0
        for stop, last in zip(stops.tolist() + [receivers.numel()], cuts.tolist() + [x[1].size(0)]):
            if stop == start:
                continue
            edges = edge_index[:, start:stop]
            # Recompute messages in backward instead of saving them for every edge.
            if torch.is_grad_enabled():
                parts.append(checkpoint(aggregate_chunk, edges, first, last, use_reentrant=False))
            else:
                parts.append(aggregate_chunk(edges, first, last))
            start, first = stop, last
        return torch.cat(parts)


class MetapathHAN(nn.Module):
    """Use attention to combine messages within and across meta-paths."""

    def __init__(self, graph: WalkGraph, config: MetapathConfig,
                 in_channels: int, out_channels: int) -> None:
        """Set up one PyG relation per meta-path and a separate self-update.

        Args:
            graph: Graph defining the global ID range of each table.
            config: Resolved meta-paths in YAML order. Attention is learned
                independently of Part 1 sampling probabilities.
            in_channels: Width of the Part 1 inputs.
            out_channels: Width of the updated node representations.
        """
        super().__init__()
        sender_tables = {
            metapath.name: metapath.edge_types[-1].target for metapath in config.metapaths
        }
        tables = sorted({config.entity_table, *sender_tables.values()})

        # PyG uses these names for parameters. Keep the YAML names for reporting.
        aliases = {table: f"table{i}" for i, table in enumerate(tables)}
        self.target_type = aliases[config.entity_table]
        self.node_rows = {}
        for table, alias in aliases.items():
            start = graph.snapshot.offsets[table]
            self.node_rows[alias] = slice(start, start + len(graph.snapshot.node_ids[table]))
        self.edge_types = {
            name: (aliases[table], f"metapath{i}", self.target_type)
            for i, (name, table) in enumerate(sender_tables.items())
        }

        metadata = (list(self.node_rows), list(self.edge_types.values()))
        self.conv = _ChunkedHANConv(in_channels, out_channels, metadata)
        self.self_transform = nn.Linear(in_channels, out_channels, bias=False)

    def forward(
        self, x: torch.Tensor, edge_groups: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute node representations and semantic attention on the full graph.

        Args:
            x: Float tensor [N, in_channels] in global node ID order.
            edge_groups: Meta-path name to long tensor [2, E] with endpoint
                IDs in row 0 and receiving entity IDs in row 1.

        Returns:
            A float tensor [N, out_channels] before the final ReLU and a
            dictionary with one scalar attention tensor per meta-path.
            The entity table shares these weights across all its nodes.
        """
        x_dict = {alias: x[rows] for alias, rows in self.node_rows.items()}
        edge_index_dict = {}
        for name, edge_type in self.edge_types.items():
            sender_type, _, receiver_type = edge_type
            senders, receivers = edge_groups[name]
            # Convert global node IDs to row numbers within the two tables.
            edge_index_dict[edge_type] = torch.stack((
                senders - self.node_rows[sender_type].start,
                receivers - self.node_rows[receiver_type].start,
            ))

        out, semantic_weights = self.conv(x_dict, edge_index_dict, return_semantic_attention_weights=True)
        target_rows = self.node_rows[self.target_type]
        updated = self.self_transform(x)
        updated[target_rows] = updated[target_rows] + out[self.target_type]

        # HAN returns weights in the order in which we passed the edge types.
        weights = semantic_weights[self.target_type]
        by_metapath = dict(zip(self.edge_types, weights)) if weights is not None else {}
        return updated, by_metapath
