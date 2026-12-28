"""Complete the six methods of WeightedPath2Vec for Part 1.

Use batched tensor operations. You may loop over meta-paths and their steps,
but not over individual walks or nodes. Do not call a library walk sampler.
Use CPU tensors for the sampler. Keep the inherited forward() and loss().
"""
import random
from typing import Any, Literal

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch_geometric.nn import Node2Vec

from part1.support.metapaths import MetapathConfig
from part1.support.walk_graph import Relation, WalkGraph


class WeightedPath2Vec(Node2Vec):
    """Learn one vector per tuple from walks guided by weighted meta-paths."""

    def __init__(self, graph: WalkGraph, config: MetapathConfig, embedding_dim: int = 64,
                 walks_per_node: int = 10, num_negative_samples: int = 5) -> None:
        """Initialize Node2Vec and save the graph and configuration.

        Args:
            graph: Snapshot graph. IDs 0 through N-1 are real, where N is
                graph.num_nodes. Reserve ID N for padding at dead ends.
            config: Entity table, meta-paths, sampling weights and this run's
                p and q. Each item in config.metapaths has weight and edge_types.
            embedding_dim: Number of coordinates per embedding.
            walks_per_node: Number of independent walks per starting node.
            num_negative_samples: Number of negatives per positive pair.

        Pass the counts, dimension, config.p and config.q to the parent, with
        sparse=True, num_nodes=N+1, an empty long edge_index of shape [2, 0],
        and walk_length=max(2, longest meta-path hop count). Set context_size=2
        because each row sent to loss() contains two IDs. The entire valid
        walk determines which pairs you create in pos_sample().
        """

        super().__init__(
            edge_index=torch.empty((2, 0), dtype=torch.long),
            num_negative_samples=num_negative_samples,
            walks_per_node=walks_per_node,
            embedding_dim=embedding_dim,
            p=config.p,
            q=config.q,
            sparse=True,
            context_size=2,
            num_nodes=(graph.num_nodes + 1),
            walk_length=max(2, max(len(m.edge_types) for m in config.metapaths)),
        )
        self.graph = graph
        self.config = config

        self.pad_id = graph.num_nodes
        self.is_wildcard = any(e == "*" for m in config.metapaths for e in m.edge_types)

        # Precompute each node's table [start, size) so neg_sample() is O(1) batched
        self.node_table_start = torch.empty(graph.num_nodes, dtype=torch.long)
        self.node_table_size = torch.empty(graph.num_nodes, dtype=torch.long)
        for table, offset in graph.snapshot.offsets.items():
            size = len(graph.snapshot.node_ids[table])
            self.node_table_start[offset: offset + size] = offset
            self.node_table_size[offset: offset + size] = size


    def _step(self, cur: torch.Tensor, prev: torch.Tensor | None,
              edge_type: Relation | Literal["*"], t: pd.Timestamp) -> torch.Tensor:
        """Choose one eligible neighbor per active walk.

        Args:
            cur: Long tensor [B] of current global node IDs.
            prev: Long tensor [B] of previous IDs, or None for the first hop.
            edge_type: Directed FK for this hop, or "*" for any FK.
            t: Graph cutoff, held fixed throughout the walk.

        Returns:
            Long tensor [B] of next IDs, using padding ID N for a dead end.

        graph.neighbors_upto(edge_type, cur, t) gives half-open ranges in
        graph.indices[edge_type].destinations. Sample uniformly on hop one.
        Later, weight each eligible x by 1/p if x equals the previous node u,
        otherwise 1 if graph.has_edge(u, x), otherwise 1/q. Normalize within
        each walk's eligible neighbors. Never look up the padding ID.
        """
        nxt = torch.full_like(cur, self.pad_id)
        active = cur != self.pad_id
        if not active.any():
            return nxt

        destinations = self.graph.indices[edge_type].destinations
        start, end = self.graph.neighbors_upto(edge_type, cur[active], t)
        deg = end - start
        has_nbr = deg > 0
        if not has_nbr.any():
            return nxt

        s, d = start[has_nbr], deg[has_nbr]
        if prev is None:
            # Hop 1: uniform over each walk's neighbors
            offset = (torch.rand(len(d), dtype=torch.float64) * d).long()
            chosen = destinations[s + offset]
        else:
            # Hop 2+: Node2Vec 2nd-order weights (1/p, 1, 1/q)
            u = prev[active][has_nbr]
            A = len(d)
            T = int(d.sum().item())
            walk_id = torch.repeat_interleave(torch.arange(A), d)
            seg_start = torch.cumsum(d, dim=0) - d
            within = torch.arange(T) - torch.repeat_interleave(seg_start, d)

            cand = destinations[torch.repeat_interleave(s, d) + within]
            prev_rep = torch.repeat_interleave(u, d)

            # Default 1/q (outward), 1 if adjacent to prev, 1/p if returning to prev
            w = torch.full((T,), 1.0 / self.q, dtype=torch.float64)
            w = torch.where(self.graph.has_edge(prev_rep, cand), 1.0, w)
            w = torch.where(cand == prev_rep, 1.0 / self.p, w)

            # Normalize within each walk and sample via per-walk CDF
            w_sum = torch.zeros(A, dtype=torch.float64).scatter_add_(0, walk_id, w)
            cdf = torch.cumsum(w / w_sum[walk_id], dim=0)
            r = torch.arange(A, dtype=torch.float64) + torch.rand(
                A,
                dtype=torch.float64
            )
            pick = torch.searchsorted(cdf, r).clamp(
                min=seg_start,
                max=seg_start + d - 1
            )
            chosen = cand[pick]

        # Write results back to the active walks that had neighbors
        active_idx = active.nonzero(as_tuple=False).squeeze(1)
        nxt[active_idx[has_nbr]] = chosen
        return nxt

    def pos_sample(self, batch: torch.Tensor) -> torch.Tensor:
        """Generate walks and pair all valid positions within each walk.

        Args:
            batch: Long tensor [B] of starting IDs from the entity table.

        Returns:
            Long tensor [P, 2] of positive pairs, or [0, 2] if none exist.

        Generate self.walks_per_node walks per start. Independently choose a
        meta-path for each walk using its weight. Follow its edge_types once,
        stopping at a dead end. Use graph.snapshot.cutoff for every step.
        For each valid prefix emit (v_i, v_j) once for every i < j. Retain
        repeated visits and duplicate pairs. Exclude padding. Do not divide
        by walk length or pair count. The same rule applies to wildcard walks.

        Example:
            C1 -> T1 -> A1 yields (C1,T1), (C1,A1) and (T1,A1).
            C1 -> T1 -> padding yields only (C1,T1).
        """

        starts = batch.repeat_interleave(self.walks_per_node)
        weights = torch.tensor(
            [m.weight for m in self.config.metapaths],
            dtype=torch.float64
        )
        mp_idx = torch.multinomial(weights, len(starts), replacement=True)
        cutoff = self.graph.snapshot.cutoff

        all_pairs = []
        for idx, mp in enumerate(self.config.metapaths):
            cur = starts[mp_idx == idx]
            if cur.numel() == 0:
                continue
            steps = [cur]
            prev = None
            for edge_type in mp.edge_types:
                nxt = self._step(cur, prev, edge_type, cutoff)
                steps.append(nxt)
                prev, cur = cur, nxt

            walks = torch.stack(steps, dim=1)  # [num_walks, L + 1]
            L = len(mp.edge_types)
            for i in range(L):
                for j in range(i + 1, L + 1):
                    valid = walks[:, j] != self.pad_id
                    if valid.any():
                        all_pairs.append(
                            torch.stack([walks[valid, i], walks[valid, j]], dim=1)
                        )

        if not all_pairs:
            return torch.empty((0, 2), dtype=torch.long)
        return torch.cat(all_pairs, dim=0)


    def neg_sample(self, pos_pairs: torch.Tensor) -> torch.Tensor:
        """Replace the second node of each pair with random nodes.

        Args:
            pos_pairs: Long tensor [P, 2] returned by pos_sample().

        Returns:
            Long tensor [P * self.num_negative_samples, 2], or [0, 2].

        For each (u, v), keep u even when it is an intermediate node. Draw
        replacements uniformly with replacement from v's table, or from all
        real nodes for the wildcard run. Exclude padding. Table IDs start at
        graph.snapshot.offsets[table] and span len(graph.snapshot.node_ids[table]).
        """
        P = pos_pairs.size(0)
        if P == 0:
            return torch.empty((0, 2), dtype=torch.long)

        K = self.num_negative_samples
        u = pos_pairs[:, 0].repeat_interleave(K)
        v = pos_pairs[:, 1].repeat_interleave(K)

        if self.is_wildcard:
            neg_v = torch.randint(0, self.graph.num_nodes, (P * K,), dtype=torch.long)
        else:
            starts = self.node_table_start[v]
            sizes = self.node_table_size[v]
            neg_v = starts + (torch.rand(P * K, dtype=torch.float64) * sizes).long()

        return torch.stack([u, neg_v], dim=1)

    def sample(self, batch: list[int] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare the two tensors used by the supplied loss.

        Args:
            batch: List or 1-D tensor of starting IDs from the loader.

        Returns:
            Positive and negative long tensors of shapes [P, 2] and [P*K, 2],
            where K is self.num_negative_samples. Both are [0, 2] if P is zero.

        Convert the batch to a long tensor. Call pos_sample() once, then pass
        those exact pairs to neg_sample().
        """
        batch_tensor = torch.as_tensor(batch, dtype=torch.long)
        pos_pairs = self.pos_sample(batch_tensor)
        neg_pairs = self.neg_sample(pos_pairs)

        return pos_pairs, neg_pairs

    def loader(self, **kwargs: Any) -> DataLoader:
        """Build a loader over all global IDs of the entity table only.

        Args:
            **kwargs: DataLoader options supplied by training, e.g. batch_size
                and shuffle. Forward them unchanged.

        Returns:
            DataLoader with collate_fn=self.sample. Each batch yields positive
            and negative pairs. Use config.entity_table and the snapshot's
            offsets and node_ids to find the starting ID range.
        """

        table = self.config.entity_table
        start = self.graph.snapshot.offsets[table]
        count = len(self.graph.snapshot.node_ids[table])
        return DataLoader(range(start, start + count), collate_fn=self.sample, **kwargs)
