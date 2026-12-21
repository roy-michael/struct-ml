"""Train on the walk pairs and return one embedding per graph node."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from part1.weightedpath_2vec import WeightedPath2Vec


def train_embedding(
    model: WeightedPath2Vec,
    *,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.01,
    device: str | torch.device = "cpu",
    on_epoch: Callable[[int, torch.Tensor, float], None] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Train with SparseAdam and the PyG loss on all valid pairs in each batch.

    Args:
        model: Sampler and trainable node embeddings for one graph snapshot.
        epochs: Number of passes over the entity table.
        batch_size: Maximum number of starting nodes per batch.
        lr: Learning rate for the embedding parameters.
        device: Device for loss computation and optimization.
        on_epoch: Optional callback receiving the one-based epoch number, a
            copy of the current CPU embeddings and the mean nonempty batch loss.

    Returns:
        A floating-point CPU tensor [real nodes, embedding_dim] in global ID
        order and a list of mean batch losses, one per epoch.

    Raises:
        ValueError: The batch size or epoch count is invalid, or a whole
            epoch yields no positive pairs.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("Use at least one epoch and one node per batch")
    model = model.to(device)
    model.train()
    loader = model.loader(batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    epoch_losses = []

    for epoch in range(epochs):
        batch_losses = []
        for pos_pairs, neg_pairs in loader:
            # An entire batch can stop before reaching its first neighbor.
            if pos_pairs.numel() == 0:
                continue
            optimizer.zero_grad()
            loss = model.loss(pos_pairs.to(device), neg_pairs.to(device))
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.detach())

        if not batch_losses:
            raise ValueError(
                f"Epoch {epoch + 1} produced no walk pairs. Check the meta-paths and graph."
            )
        epoch_losses.append(torch.stack(batch_losses).mean().item())
        if on_epoch is not None:
            on_epoch(epoch + 1, _tuple_embeddings(model), epoch_losses[-1])

    return _tuple_embeddings(model), epoch_losses


@torch.no_grad()
def _tuple_embeddings(model: WeightedPath2Vec) -> torch.Tensor:
    """Copy the embedding vectors for all real tuples to the CPU.

    Args:
        model: Model with the padding ID after the last real node.

    Returns:
        Detached floating-point tensor [real nodes, embedding_dim] without padding.
    """
    return model()[:model.graph.num_nodes].cpu().clone()
