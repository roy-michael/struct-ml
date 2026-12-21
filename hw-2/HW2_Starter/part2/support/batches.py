"""Prepare exact message-passing batches for the task's target tuples."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache

import torch

from part1.support.walk_graph import WalkGraph
from part2.support.experiment_inputs import ExperimentInputs, expand_ranges, neighbor_pairs

Subgraph = tuple[torch.Tensor, dict[str, torch.Tensor]]


@dataclass(frozen=True)
class Batch:
    """Inputs for a group of B task rows.

    Attributes:
        x: Frozen node inputs, a float tensor [N, D] on the model device.
        edge_groups: Group name to long tensor [2, E] of sender and receiver
            IDs indexing x. The MLP receives an empty dictionary.
        target_ids: Long tensor [B] of indices into x, including repeats.
        row_ids: CPU long tensor [B] of positions in the original task table,
            or None for a full batch in table order.
    """

    x: torch.Tensor
    edge_groups: dict[str, torch.Tensor]
    target_ids: torch.Tensor
    row_ids: torch.Tensor | None = None


def _incoming(edges: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    """Select incoming edges for a batch of receivers.

    Args:
        edges: Long tensor [2, E] sorted by receiver ID in row 1.
        nodes: Long vector of distinct receiver IDs.

    Returns:
        Long tensor [2, M] with all M matching edges in receiver request order.
    """
    receivers = edges[1]
    start = torch.searchsorted(receivers, nodes)
    end = torch.searchsorted(receivers, nodes, right=True)
    _, indices = expand_ranges(start, end)
    return edges[:, indices]


def _local_ids(targets: torch.Tensor, groups: dict[str, torch.Tensor]) -> Subgraph:
    """Map global edge IDs to indices within a subgraph.

    Args:
        targets: Long vector of target IDs, including isolated targets.
        groups: Group name to long tensor [2, E] with global node IDs.

    Returns:
        Sorted vector of distinct global node IDs and the same edge groups
        indexed locally into that vector.
    """
    nodes = torch.unique(torch.cat([targets, *(edges.flatten() for edges in groups.values())]))
    local_groups = {name: torch.searchsorted(nodes, edges) for name, edges in groups.items()}
    return nodes, local_groups


def _fk_subgraph(graph: WalkGraph, targets: torch.Tensor) -> Subgraph:
    """Gather the two-hop subgraph needed by the two FK-MPNN layers.

    Args:
        graph: Graph for this phase with direct FK neighbors indexed by "*".
        targets: Long vector of global target IDs.

    Returns:
        Sorted global node IDs and a single "fk" group of local edges into
        the targets and their immediate neighbors.
    """
    _, neighbors = neighbor_pairs(graph, targets, "*")
    receivers = torch.unique(torch.cat((targets, neighbors)))
    positions, senders = neighbor_pairs(graph, receivers, "*")
    return _local_ids(targets, {"fk": torch.stack((senders, receivers[positions]))})


def _target_batches(ids: torch.Tensor, batch_size: int) -> Iterator[tuple[tuple[int, ...], torch.Tensor]]:
    """Keep all task rows for the same target in one batch.

    Args:
        ids: Long vector of global target IDs in task row order.
        batch_size: Maximum number of distinct targets per batch.

    Yields:
        A tuple of unique target IDs and a long vector of task row positions.
    """
    row_order = ids.argsort(stable=True)
    targets, counts = torch.unique_consecutive(ids[row_order], return_counts=True)
    boundaries = torch.cat((counts.new_zeros(1), counts.cumsum(0))).tolist()
    for start in range(0, targets.numel(), batch_size):
        stop = min(start + batch_size, targets.numel())
        target_nodes = targets[start:stop]
        row_ids = row_order[boundaries[start]:boundaries[stop]]
        yield tuple(target_nodes.tolist()), row_ids


class _SubgraphBatches:
    """Load only the node vectors needed for one subgraph at a time."""

    def __init__(self, embeddings: torch.Tensor, ids: torch.Tensor, batch_size: int,
                 get_subgraph: Callable[[tuple[int, ...]], Subgraph], device: str | torch.device) -> None:
        """Group task rows by target and retain the subgraph builder.

        Args:
            embeddings: CPU float tensor [N, D] of frozen node vectors.
            ids: Long vector of global target IDs in task row order.
            batch_size: Maximum number of distinct target nodes per batch.
            get_subgraph: Function mapping a tuple of target IDs to a
                vector of global IDs and edge groups with local IDs.
            device: Destination device for the model inputs.
        """
        self.embeddings = embeddings
        self.ids = ids
        self.targets = list(_target_batches(ids, batch_size))
        self.get_subgraph = get_subgraph
        self.device = device

    def __iter__(self) -> Iterator[Batch]:
        """Yield batches with local IDs and original task row positions."""
        for targets, row_ids in self.targets:
            nodes, groups = self.get_subgraph(targets)
            local_ids = torch.searchsorted(nodes, self.ids[row_ids])
            # Gather the vectors for one batch at a time to limit memory use.
            x = self.embeddings[nodes].to(device=self.device, dtype=torch.float32)
            edges = {name: edge_index.to(self.device) for name, edge_index in groups.items()}
            yield Batch(x, edges, local_ids.to(self.device), row_ids)


def make_batches(
    phase: ExperimentInputs, run: str, device: str | torch.device, batch_size: int,
) -> tuple[Iterable[Batch], Iterable[Batch]]:
    """Prepare model inputs for training and evaluation at a single cutoff.

    Args:
        phase: Aligned graph, frozen embeddings, edge groups and task IDs.
        run: One of "mlp", "fk_mpnn", "metapath_rgcn" and "han".
        device: Destination device for the model inputs.
        batch_size: Maximum distinct targets per FK-MPNN or R-GCN batch.

    Returns:
        Reusable training and evaluation iterables. The MLP and HAN each
        receive one full batch per split. The other models use subgraphs.
    """
    if run in ("fk_mpnn", "metapath_rgcn"):
        # Reuse recent subgraphs without retaining a copy for every batch.
        @lru_cache(maxsize=8)
        def get_subgraph(targets: tuple[int, ...]) -> Subgraph:
            """Return sorted global IDs and local edges for these targets."""
            nodes = torch.tensor(targets)
            if run == "fk_mpnn":
                return _fk_subgraph(phase.graph, nodes)
            groups = {name: _incoming(edges, nodes) for name, edges in phase.metapath_edges.items()}
            return _local_ids(nodes, groups)

        return (_SubgraphBatches(phase.embeddings, phase.train_ids, batch_size, get_subgraph, device),
                _SubgraphBatches(phase.embeddings, phase.eval_ids, batch_size, get_subgraph, device))

    # HAN computes semantic attention across the target table. The MLP
    # reads the target vectors directly and needs no message edges.
    x = phase.embeddings.to(device=device, dtype=torch.float32)
    groups = phase.metapath_edges if run == "han" else {}
    edges = {name: edge_index.to(device) for name, edge_index in groups.items()}
    return ((Batch(x, edges, phase.train_ids.to(device)),),
            (Batch(x, edges, phase.eval_ids.to(device)),))
