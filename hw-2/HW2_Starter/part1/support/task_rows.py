"""Align HW1 task rows with a cutoff graph. Both parts use the same lookup rule."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from relbench.base import Database, Dataset, EntityTask, Table

from part1.support.walk_graph import Relation, WalkGraph

RowMode = Literal["direct", "neighbor_mean"]


def _keys(table: Table) -> pd.Index:
    """Return primary keys in database row order, using row numbers for keyless tables."""
    return pd.Index(table.df[table.pkey_col]) if table.pkey_col else pd.RangeIndex(len(table.df))


def _times(table: Table) -> np.ndarray:
    """Return int64 nanosecond timestamps, treating static rows as always visible."""
    if table.time_col is None:
        return np.full(len(table.df), np.iinfo(np.int64).min, dtype=np.int64)
    times = pd.DatetimeIndex(pd.to_datetime(table.df[table.time_col])).as_unit("ns")
    return np.where(times.isna(), np.iinfo(np.int64).max, times.asi8)


def choose_row_mode(dataset: Dataset, db: Database, task: EntityTask,
                    tables: dict[str, Table]) -> RowMode:
    """Choose one rule across phases without inspecting labels.

    Args:
        dataset: HW1 dataset with validation and test cutoffs.
        db: Task-visible database before applying time cutoffs.
        task: Entity task defining the ID and time columns.
        tables: Task tables keyed by train, val and test.

    Returns:
        'neighbor_mean' for every row if any validation or test entity is
        missing at its cutoff, otherwise 'direct'.
    """
    entity = db.table_dict[task.entity_table]
    keys, times = _keys(entity), _times(entity)
    for split, cutoff in (("val", dataset.val_timestamp), ("test", dataset.test_timestamp)):
        positions = keys.get_indexer(tables[split].df[task.entity_col])
        if (positions < 0).any() or (times[positions] > pd.Timestamp(cutoff).value).any():
            return "neighbor_mean"
    return "direct"


@dataclass(frozen=True)
class TaskRows:
    """Indices into one snapshot for a fixed sequence of task rows.

    Attributes:
        ids: Long tensor [R] of global IDs in direct mode, otherwise None.
        links: Directed relation to int64 [2, E] (row index, snapshot neighbor).
        neighbors: Long tensor [2, U] of distinct row-neighbor pairs across FKs.
        size: Number R of task rows, including repeats.
    """

    ids: torch.Tensor | None
    links: dict[Relation, np.ndarray]
    neighbors: torch.Tensor
    size: int

    def vectors(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Gather one input vector per task row.

        Args:
            embeddings: CPU float tensor [N, D] of real snapshot embeddings.

        Returns:
            Float tensor [R, D] in task order. An empty neighborhood gives zero.
        """
        if self.ids is not None:
            return embeddings[self.ids]
        rows, nodes = self.neighbors
        total = embeddings.new_zeros((self.size, embeddings.size(1)))
        total.index_add_(0, rows, embeddings[nodes])
        return total / torch.bincount(rows, minlength=self.size).clamp_min(1)[:, None]


def map_task_rows(graph: WalkGraph, db: Database, task: EntityTask,
                  rows: pd.DataFrame, mode: RowMode) -> TaskRows:
    """Prepare a reusable ID lookup or time-filtered neighbor lists.

    Args:
        graph: Graph at this phase's fixed cutoff.
        db: Task-visible database including rows after that cutoff. Only the
            entity's first-hop links can be looked up beyond the cutoff.
        task: HW1 task defining the entity table and key columns.
        rows: Training or evaluation rows in prediction order.
        mode: Rule returned by choose_row_mode().

    Returns:
        TaskRows mapping each row to its node or distinct known FK neighbors.
        Both endpoints must exist by prediction time. Neighbors must also be
        real nodes in the cutoff graph. No label columns are read.
    """
    name, snapshot = task.entity_table, graph.snapshot
    keys = rows[task.entity_col]
    if mode == "direct":
        ids = snapshot.global_ids(name, keys)
        return TaskRows(torch.from_numpy(ids), {}, torch.empty((2, 0), dtype=torch.long), len(rows))

    entity = db.table_dict[name]
    positions = _keys(entity).get_indexer(keys)
    times = pd.DatetimeIndex(pd.to_datetime(rows[task.time_col])).as_unit("ns")
    if times.hasnans:
        raise ValueError("Each task row needs a valid prediction timestamp")
    present = positions >= 0
    present[present] = _times(entity)[positions[present]] <= times.asi8[present]
    queries = pd.DataFrame({"key": keys.to_numpy(), "row": np.arange(len(rows)),
                            "time": times.asi8}).loc[present]
    links = {}
    for rel in snapshot.edges:
        if rel.source != name:
            continue
        # A reverse FK is stored on the neighbor. A forward FK is on the entity.
        owner, column = rel.fk
        table = db.table_dict[owner]
        left, right = _keys(table), table.df[column].to_numpy()
        if rel.reverse:
            left, right = right, left
        neighbor = db.table_dict[rel.target]
        local = snapshot.node_ids[rel.target].get_indexer(right)
        valid = (local >= 0) & pd.notna(left)
        pairs = pd.DataFrame({"key": np.asarray(left)[valid], "node": local[valid]})
        matched = queries.merge(pairs, on="key")
        # A training row can predate neighbors that are visible at the cutoff.
        visible_keys = snapshot.node_ids[rel.target]
        dates = _times(neighbor)[_keys(neighbor).get_indexer(visible_keys)]
        matched = matched.loc[dates[matched["node"].to_numpy()] <= matched["time"].to_numpy()]
        links[rel] = np.stack((matched["row"].to_numpy(dtype=np.int64),
                               matched["node"].to_numpy(dtype=np.int64) + snapshot.offsets[rel.target]))

    all_links = np.concatenate(list(links.values()), axis=1) if links else np.empty((2, 0), dtype=np.int64)
    distinct = torch.from_numpy(np.unique(all_links, axis=1))
    return TaskRows(None, links, distinct, len(rows))
