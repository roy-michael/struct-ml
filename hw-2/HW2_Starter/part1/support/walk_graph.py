"""Build the cutoff graph and find the neighbors a walk can visit.

A forward edge goes from the tuple with the foreign key to the tuple it
points to. A reverse edge goes the other way.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from relbench.base import Database, Table
from relbench.modeling.graph import make_pkey_fkey_graph


@dataclass(frozen=True)
class Relation:
    """One direction of a foreign key, from source table to target table.

    Attributes:
        source: Table the walk leaves.
        target: Table the walk enters.
        fk: (table, column) declaring the foreign key in either direction.
        reverse: True when walking toward the row holding the foreign key.
    """

    source: str
    target: str
    fk: tuple[str, str]
    reverse: bool


@dataclass(frozen=True)
class Snapshot:
    """Map visible tuples and edges to global node IDs at one cutoff.

    Attributes:
        cutoff: Inclusive visibility timestamp.
        node_ids: Original keys per table in snapshot order, or original row
            positions if the table lacks a primary key.
        offsets: Global ID of the first node in each table.
        edges: Integer arrays [2, edges] per relation, source IDs above target IDs.
    """

    cutoff: pd.Timestamp
    node_ids: dict[str, pd.Index]
    offsets: dict[str, int]
    edges: dict[Relation, np.ndarray]

    @property
    def num_nodes(self) -> int:
        """Number of real nodes across all tables, excluding padding."""
        return sum(map(len, self.node_ids.values()))

    def global_ids(self, table: str, keys: Iterable) -> np.ndarray:
        """Look up each tuple's global node ID in this snapshot.

        Args:
            table: Name of the table containing the keys.
            keys: One-dimensional sequence of original keys in task row order.

        Returns:
            Integer array [rows] in input order, preserving repeated keys.

        Raises:
            ValueError: A key is missing or absent at the snapshot cutoff.
        """
        index = pd.Index(keys)
        positions = self.node_ids[table].get_indexer(index)
        missing = (positions < 0) | index.isna()
        if missing.any():
            raise ValueError(f"{table}: {missing.sum()} task rows lack a node at {self.cutoff}")
        return positions + self.offsets[table]


def build_snapshot(db: Database, cutoff: pd.Timestamp | str) -> Snapshot:
    """Construct a structure-only graph of visible tuples without changing HW1 data.

    Args:
        db: RelBench database with table, key and timestamp metadata.
        cutoff: Latest allowed timestamp. Undated tables are always visible.

    Returns:
        Snapshot with contiguous IDs and both directions of every visible FK edge.

    Raises:
        ValueError: The cutoff is invalid or a visible node key is null or duplicated.
    """
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff):
        raise ValueError("A snapshot needs a valid cutoff")
    frames, ids, offsets = {}, {}, {}
    size = 0
    for name, table in sorted(db.table_dict.items()):
        frame = table.df
        positions = np.arange(len(frame))
        if table.time_col is not None:
            visible = pd.to_datetime(frame[table.time_col]).le(cutoff).to_numpy()
            frame, positions = frame.loc[visible], positions[visible]
        keys = pd.Index(frame[table.pkey_col] if table.pkey_col is not None else positions)
        if keys.hasnans or not keys.is_unique:
            raise ValueError(f"{name}: node keys must be unique and non-null")
        frames[name], ids[name], offsets[name] = frame, keys, size
        size += len(keys)

    # RelBench expects each FK to hold a row number in its target table.
    # Make a copy for the graph and keep the original keys for task rows.
    tables = {}
    for name, frame in frames.items():
        table = db.table_dict[name]
        # A task can hide an FK column. Only use columns the task can see.
        foreign_keys = {
            column: target for column, target in sorted(table.fkey_col_to_pkey_table.items())
            if column in frame
        }
        columns = {}
        if table.pkey_col is not None:
            columns[table.pkey_col] = np.arange(len(frame))
        if table.time_col is not None:
            columns[table.time_col] = pd.to_datetime(frame[table.time_col]).array
        for column, target in foreign_keys.items():
            rows = ids[target].get_indexer(pd.Index(frame[column]))
            remapped = pd.array(rows, dtype="Int64")
            remapped[rows < 0] = pd.NA
            columns[column] = remapped
        table_rows = pd.DataFrame(columns, index=pd.RangeIndex(len(frame)))
        tables[name] = Table(table_rows, foreign_keys, table.pkey_col, table.time_col)

    data, _ = make_pkey_fkey_graph(Database(tables), {name: {} for name in tables})
    edges = {}
    for source, table in tables.items():
        for column, target in table.fkey_col_to_pkey_table.items():
            fk = (source, column)
            for relation, label in (
                (Relation(source, target, fk, False), f"f2p_{column}"),
                (Relation(target, source, fk, True), f"rev_f2p_{column}"),
            ):
                edge_index = data[relation.source, label, relation.target].edge_index.numpy()
                offset = np.array([[offsets[relation.source]], [offsets[relation.target]]])
                edges[relation] = edge_index + offset
    return Snapshot(cutoff, ids, offsets, edges)


def build_graph(db: Database, cutoff: pd.Timestamp | str | None = None) -> WalkGraph:
    """Index the graph for fast neighbor and adjacency queries.

    Args:
        db: RelBench database returned by the task.
        cutoff: Inclusive phase cutoff, or None to include all dated rows.

    Returns:
        WalkGraph with one neighbor index per FK direction and one wildcard index.
    """
    table_times = {
        name: pd.DatetimeIndex(pd.to_datetime(table.df[table.time_col]))
        for name, table in db.table_dict.items() if table.time_col is not None
    }
    if cutoff is None:
        cutoff = pd.Timestamp.max
        if any(times.tz is not None for times in table_times.values()):
            cutoff = cutoff.tz_localize("UTC")

    snapshot = build_snapshot(db, cutoff)
    # timestamps[node_id] is the date of that node.
    # Give nodes with no time column the earliest date so every cutoff includes them.
    timestamps = np.full(snapshot.num_nodes, np.iinfo(np.int64).min, dtype=np.int64)
    for table, times in table_times.items():
        visible_times = times[times <= snapshot.cutoff].as_unit("ns").asi8
        offset = snapshot.offsets[table]
        timestamps[offset:offset + len(visible_times)] = visible_times
    return WalkGraph(snapshot, timestamps)


@dataclass
class NeighborIndex:
    """Store consecutive neighbor lists for a single edge type.

    Attributes:
        source_offset: Global ID of the first source node.
        row_ptr: Long tensor [sources + 1] of list boundaries in destinations.
        destinations: Long tensor [edges] of neighbor IDs, oldest first per source.
        timestamps: Long tensor [edges] of corresponding times in Unix nanoseconds.
    """

    source_offset: int
    row_ptr: torch.Tensor
    destinations: torch.Tensor
    timestamps: torch.Tensor

    def ranges(self, sources: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate each source's complete neighbor list.

        Args:
            sources: CPU long tensor [B] of global IDs in the source table.

        Returns:
            Two long tensors [B] of inclusive starts and exclusive ends in
            destinations. Equal bounds indicate an empty neighbor list.

        Raises:
            ValueError: A node is outside the source table.
        """
        # Subtract the first ID in the source table to get the row in this table.
        local = sources - self.source_offset
        if ((local < 0) | (local >= self.row_ptr.numel() - 1)).any():
            raise ValueError("Source ID outside the relation's source table")
        return self.row_ptr[local], self.row_ptr[local + 1]


def _index(
    keys: np.ndarray, num_nodes: int, offset: int, count: int, timestamps: np.ndarray
) -> NeighborIndex:
    """Build the time-sorted neighbor lists for one edge type.

    Args:
        keys: Unique integer edge IDs [edges] encoded as source * num_nodes + target.
        num_nodes: Total number of real nodes in this snapshot.
        offset: Global ID of the first source node.
        count: Number of source nodes.
        timestamps: Integer array [num_nodes] of times in Unix nanoseconds.

    Returns:
        Neighbor index with a list for every source, including isolated nodes.
    """
    # Get the source and target IDs back from each edge key.
    sources, destinations = np.divmod(keys, max(num_nodes, 1))
    destination_times = timestamps[destinations]
    # Group neighbors by source. Put the oldest neighbors first in each list.
    order = np.lexsort((destinations, destination_times, sources))
    degrees = np.bincount(sources - offset, minlength=count)
    # Add up the list lengths to find where each list starts.
    row_ptr = np.concatenate(([0], degrees.cumsum()))
    return NeighborIndex(
        offset,
        torch.from_numpy(row_ptr),
        torch.from_numpy(destinations[order]),
        torch.from_numpy(destination_times[order]),
    )


class WalkGraph:
    """Keep a neighbor list for each FK and direction. '*' uses all FKs."""

    def __init__(self, snapshot: Snapshot, timestamps: np.ndarray) -> None:
        """Index the snapshot by relation and by distinct adjacent node pairs.

        Args:
            snapshot: Visible nodes and FK edges for this phase.
            timestamps: Integer array [num_nodes] of node times in Unix nanoseconds.
        """
        self.snapshot = snapshot
        self.num_nodes = snapshot.num_nodes
        self.indices = {}
        all_keys = []
        for relation, edge_index in snapshot.edges.items():
            # The first row of edge_index holds source IDs. The second holds target IDs.
            sources, targets = edge_index
            # Give each (source, target) pair one number so we can look it up.
            keys = np.unique(sources * self.num_nodes + targets)
            self.indices[relation] = _index(
                keys, self.num_nodes, snapshot.offsets[relation.source],
                len(snapshot.node_ids[relation.source]), timestamps,
            )
            all_keys.append(keys)
        # '*' counts a neighbor once, even if several FKs lead to it.
        union = np.unique(np.concatenate(all_keys)) if all_keys else np.empty(0, dtype=np.int64)
        self.indices["*"] = _index(union, self.num_nodes, 0, self.num_nodes, timestamps)
        self._edge_keys = torch.from_numpy(union)

    def neighbors_upto(
        self, edge_type: Relation | Literal["*"], v: torch.Tensor,
        t: pd.Timestamp | str | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate candidate neighbors visible at or before t in the current snapshot.

        Args:
            edge_type: A resolved FK direction, or "*" to use all FK neighbors.
            v: CPU long tensor [B] of current node IDs, excluding padding.
            t: One cutoff date or a CPU long tensor [B] of Unix nanosecond cutoffs.

        Returns:
            Two long tensors [B] of list boundaries. For position i, use
            self.indices[edge_type].destinations[start[i]:end[i]]. A node with
            no eligible neighbors has start[i] == end[i].
        """
        index = self.indices[edge_type]
        start, end = index.ranges(v)
        if not isinstance(t, torch.Tensor):
            cutoff = pd.Timestamp(t)
            if pd.isna(cutoff):
                raise ValueError("Neighbor lookup needs a valid cutoff")
            t = cutoff.value
            # All neighbors in the snapshot are already available by this time.
            if t >= self.snapshot.cutoff.value:
                return start, end

        # Find where each list first goes past time t.
        low, high = start, end
        while (low < high).any():
            active = low < high
            mid = (low + high) // 2
            # Keep indices in bounds, even for lists we finished searching.
            visible = index.timestamps[mid.clamp(max=index.timestamps.numel() - 1)] <= t
            low = torch.where(active & visible, mid + 1, low)
            high = torch.where(active & ~visible, mid, high)
        return start, low

    def has_edge(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Check adjacency through any FK in either direction.

        Args:
            u: CPU long tensor [B] of previous node IDs.
            x: CPU long tensor [B] of corresponding candidate node IDs.

        Returns:
            Boolean tensor [B], true for adjacent pairs and false for invalid IDs.
        """
        keys = u * self.num_nodes + x
        if self._edge_keys.numel() == 0:
            return torch.zeros_like(keys, dtype=torch.bool)
        valid = (u >= 0) & (u < self.num_nodes) & (x >= 0) & (x < self.num_nodes)
        positions = torch.searchsorted(self._edge_keys, keys)
        # Check that we found the exact edge key.
        return valid & (self._edge_keys[positions.clamp(max=len(self._edge_keys) - 1)] == keys)
