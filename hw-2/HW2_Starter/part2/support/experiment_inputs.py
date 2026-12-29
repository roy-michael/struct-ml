"""Prepare the graphs, embeddings, and task rows for the two Part 2 phases."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from functools import cached_property

import numpy as np
import pandas as pd
import torch
from relbench.base import Dataset, EntityTask, Table

from part1.support.metapaths import MetapathConfig, load_metapaths
from part1.support.task_rows import RowMode, TaskRows, choose_row_mode, map_task_rows
from part1.support.walk_graph import Relation, Snapshot, WalkGraph, build_graph


def expand_ranges(start: torch.Tensor, end: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten a batch of half-open intervals.

    Args:
        start: Long tensor [B] of first indices.
        end: Long tensor [B] of exclusive upper bounds.

    Returns:
        Two aligned long tensors [E] of interval IDs and indices in the intervals.
    """
    counts = end - start
    total = int(counts.sum())
    positions = torch.arange(start.numel()).repeat_interleave(counts, output_size=total)
    list_starts = counts.cumsum(0) - counts
    offsets = torch.arange(total) - list_starts[positions]
    return positions, start[positions] + offsets


def neighbor_pairs(graph: WalkGraph, nodes: torch.Tensor, edge_type: Relation | Literal["*"]
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up outgoing neighbors at the graph cutoff.

    Args:
        graph: Cutoff graph.
        nodes: Long tensor [B] of source IDs.
        edge_type: Directed FK or "*" for all direct neighbors.

    Returns:
        Aligned long tensors [E] of positions in nodes and global neighbor IDs.
    """
    start, end = graph.neighbors_upto(edge_type, nodes, graph.snapshot.cutoff)
    positions, indices = expand_ranges(start, end)
    neighbors = graph.indices[edge_type].destinations[indices]
    return positions, neighbors


def _metapath_edges(graph: WalkGraph, start_nodes: torch.Tensor,
                    edge_types: tuple[Relation | Literal["*"], ...]) -> torch.Tensor:
    """Find distinct endpoint-to-start messages for one complete meta-path.

    Args:
        graph: Cutoff graph.
        start_nodes: Long tensor of global entity IDs.
        edge_types: Directed hops to follow in order.

    Returns:
        Long tensor [2, E] of (sender, receiver) columns sorted by receiver.
    """
    starts = current = start_nodes
    for edge_type in edge_types:
        if current.numel() == 0:
            break
        positions, neighbors = neighbor_pairs(graph, current, edge_type)
        # If two paths from the same start reach the same node at this step,
        # their remaining steps will be the same. Keep the pair once.
        pairs = torch.unique(starts[positions] * graph.num_nodes + neighbors)
        starts = pairs // graph.num_nodes
        current = pairs % graph.num_nodes

    # Paths go from the start to the endpoint. Messages go back to the start.
    return torch.stack((current, starts))


def build_message_edges(graph: WalkGraph, metapaths: MetapathConfig | None = None
                        ) -> dict[str, torch.Tensor]:
    """Build the neighborhoods used by the message-passing models.

    Args:
        graph: Graph at the current cutoff.
        metapaths: Resolved settings, or None to group all immediate FK neighbors.

    Returns:
        One entry per meta-path, or just "fk". Each long tensor [2, E] contains
        senders above receivers, sorted by receiver. Sampling weights and p, q
        have no role here. R-GCN and HAN use the same distinct endpoints.
    """
    if metapaths is None:
        nodes = torch.arange(graph.num_nodes)
        positions, neighbors = neighbor_pairs(graph, nodes, "*")
        return {"fk": torch.stack((neighbors, nodes[positions]))}

    table = metapaths.entity_table
    offset = graph.snapshot.offsets[table]
    start_nodes = torch.arange(offset, offset + len(graph.snapshot.node_ids[table]))
    # Limit temporary joins. Disjoint, sorted starts preserve order and deduplication.
    return {
        metapath.name: torch.cat([
            _metapath_edges(graph, starts, metapath.edge_types)
            for starts in start_nodes.split(32)
        ], dim=1)
        for metapath in metapaths.metapaths
    }


@dataclass(frozen=True)
class ExperimentInputs:
    """Frozen graph inputs and aligned supervised rows for one evaluation phase.

    ID tensors are long vectors in task order. Embeddings are a float matrix
    indexed by graph ID. Only validation exposes its labels to the script.
    """

    split: str
    row_mode: RowMode
    graph: WalkGraph
    embeddings: torch.Tensor
    metapath_edges: dict[str, torch.Tensor]
    metapath_config: MetapathConfig
    train_ids: torch.Tensor
    train_labels: np.ndarray
    eval_ids: torch.Tensor
    eval_table: Table | None

    @cached_property
    def fk_edges(self) -> dict[str, torch.Tensor]:
        """Materialize the full FK group when needed for a full-graph check."""
        return build_message_edges(self.graph)


def _embedding_matrix(graph: WalkGraph, saved: dict, split: str) -> torch.Tensor:
    """Check the saved vectors and rescale each table for the current graph.

    Args:
        graph: Unmodified cutoff graph.
        saved: Part 1 record containing vectors and node order.
        split: "val" or "test" for diagnostics.

    Returns:
        Detached CPU tensor [real nodes, embedding dimension].

    Raises:
        ValueError: The timestamps, keys or embedding matrix are incompatible.
    """
    # A matrix can have the right size and still have its tuple rows reordered.
    snapshot = graph.snapshot
    node_keys = {table: keys.tolist() for table, keys in snapshot.node_ids.items()}
    if not isinstance(saved, dict) or saved.get("cutoff") != snapshot.cutoff.isoformat():
        raise ValueError(f"{split}: saved embeddings must use the graph's cutoff")
    if saved.get("offsets") != snapshot.offsets or saved.get("node_keys") != node_keys:
        raise ValueError(f"{split}: saved embedding rows do not match the graph node IDs")

    matrix = saved.get("embeddings")
    if (not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or
            matrix.shape[0] != graph.num_nodes or matrix.shape[1] == 0 or
            not matrix.is_floating_point() or not torch.isfinite(matrix).all()):
        raise ValueError(f"{split}: expected one finite embedding vector per graph node")
    # Use one RMS per table and phase, before any neighbor averaging.
    # Leave the saved Part 1 vectors untouched and avoid a full-size squared tensor.
    matrix = matrix.detach()
    scaled = torch.empty_like(matrix)
    for table, start in snapshot.offsets.items():
        stop = start + len(snapshot.node_ids[table])
        block = matrix[start:stop]
        if block.numel():
            rms = torch.linalg.vector_norm(block, dtype=torch.float64) / block.numel() ** 0.5
            torch.div(block, rms if rms > 0 else 1.0, out=scaled[start:stop])
    return scaled


def _add_row_targets(graph: WalkGraph, embeddings: torch.Tensor, entity: str, rows: TaskRows
                     ) -> tuple[WalkGraph, torch.Tensor, torch.Tensor]:
    """Give each fallback prediction its own target ID without altering Part 1.

    Args:
        graph: Original graph at this phase's cutoff.
        embeddings: Frozen float matrix of real graph nodes.
        entity: Entity table name.
        rows: Time-filtered links for training and evaluation rows together.

    Returns:
        Graph with extra receivers, aligned frozen vectors and long target IDs.
        Only a row's known links connect it to real nodes. A row cannot send
        messages to other rows or change the neighbors of an original node.
    """
    snapshot = graph.snapshot
    # Keep each table contiguous for HAN. Insert the query rows at the end
    # of the entity block and shift all later node IDs by the same amount.
    idx = snapshot.offsets[entity] + len(snapshot.node_ids[entity])
    keys = snapshot.node_ids.copy()
    keys[entity] = keys[entity].append(pd.RangeIndex(-rows.size, 0))
    offsets, size = {}, 0
    for table, index in keys.items():
        offsets[table] = size
        size += len(index)
    edges = {}
    for relation, pairs in snapshot.edges.items():
        shifted = pairs + (pairs >= idx) * rows.size
        if relation in rows.links:
            row, sender = rows.links[relation]
            extra = np.stack((row + idx, sender + (sender >= idx) * rows.size))
            shifted = np.concatenate([shifted, extra], axis=1)
        edges[relation] = shifted
    augmented = Snapshot(snapshot.cutoff, keys, offsets, edges)
    # The row links were filtered at prediction time. All further lookups
    # are at the phase cutoff and stay inside the original snapshot.
    graph = WalkGraph(augmented, np.full(size, snapshot.cutoff.value, dtype=np.int64))
    x = torch.cat([embeddings[:idx], rows.vectors(embeddings), embeddings[idx:]])
    return graph, x, torch.arange(idx, idx + rows.size)


def load_experiment_inputs(dataset: Dataset, task: EntityTask, metapath_file: str | Path,
                           embeddings_path: str | Path) -> Iterator[ExperimentInputs]:
    """Load, validate and align the two Part 1 matrices for supervised training.

    Args:
        dataset: Original HW1 dataset with both cutoff timestamps.
        task: Original HW1 prediction task.
        metapath_file: The same student-defined metapaths.yaml used in Part 1.
        embeddings_path: Matching part1_embeddings.pt from Part 1.

    Yields:
        Validation inputs, then test inputs for refitting on train + validation.

    Raises:
        ValueError: The files, graph metadata or cutoff dates do not agree.
    """
    saved = torch.load(embeddings_path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(saved, dict) or saved.get("task") != task.name:
        raise ValueError(f"Use a Part 1 embedding file saved for task {task.name}")

    db = task.get_db(upto_test_timestamp=False)
    tables = {split: task.get_table(split) for split in ("train", "val", "test")}
    train, val, test = tables.values()
    mode = choose_row_mode(dataset, db, task, tables)
    if mode != saved.get("row_mode"):
        raise ValueError("Task row lookup changed. Rerun Part 1 on this HW1 dataset.")
    for split, cutoff, eval_table in (
        ("val", dataset.val_timestamp, val),
        ("test", dataset.test_timestamp, test),
    ):
        graph = build_graph(db, cutoff)
        embeddings = _embedding_matrix(graph, saved.get(split), split)
        config = load_metapaths(metapath_file, graph)
        if saved.get("metapath_fingerprint") != config.fingerprint():
            raise ValueError("Use the metapaths.yaml used to train part1_embeddings.pt, "
                             "or rerun Part 1 after changing your meta-paths or weights.")
        if config.entity_table != task.entity_table:
            raise ValueError("The meta-paths must start at the task's entity table")

        times = pd.to_datetime(eval_table.df[task.time_col])
        if times.empty or times.isna().any() or times.min() < graph.snapshot.cutoff:
            raise ValueError(f"{split}: use a graph cutoff at or before every prediction date")

        # Use the IDs from this graph for both training and scoring.
        train_rows = train.df if split == "val" else pd.concat([train.df, val.df])
        rows = map_task_rows(graph, db, task, pd.concat([train_rows, eval_table.df]), mode)
        if rows.ids is not None:
            ids = rows.ids
        else:
            graph, embeddings, ids = _add_row_targets(graph, embeddings, task.entity_table, rows)
        yield ExperimentInputs(
            split=split,
            row_mode=mode,
            graph=graph,
            embeddings=embeddings,
            metapath_edges=build_message_edges(graph, config),
            metapath_config=config,
            train_ids=ids[:len(train_rows)],
            train_labels=train_rows[task.target_col].to_numpy(),
            eval_ids=ids[len(train_rows):],
            # RelBench holds the test labels and scores test predictions itself.
            eval_table=eval_table if split == "val" else None,
        )
        del graph, embeddings
