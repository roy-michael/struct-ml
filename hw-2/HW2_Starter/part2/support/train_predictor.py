"""Shared batching, training, and scoring for the Part 2 models."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from relbench.base import EntityTask, Table
from relbench.metrics import roc_auc as binary_auc
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from part2.support.batches import Batch


@dataclass(frozen=True)
class Targets:
    """Training labels and the conversion from scores to task predictions.

    Attributes:
        kind: RelBench task type name.
        values: Tensor [T] for T training rows. Long class indices for
            multiclass, floats for binary or standardized regression labels.
        classes: Sorted class labels for classification, otherwise None.
        mean: Training label mean for regression.
        scale: Training label standard deviation, or 1 if constant.
    """

    kind: str
    values: torch.Tensor
    classes: np.ndarray | None = None
    mean: float = 0.0
    scale: float = 1.0

    @property
    def out_channels(self) -> int:
        """Return the number of raw prediction scores per task row."""
        return len(self.classes) if self.kind == "MULTICLASS_CLASSIFICATION" else 1

    def loss(self, logits: torch.Tensor, row_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the mean training loss for a batch of task rows.

        Args:
            logits: Float tensor [B, out_channels] of raw scores.
            row_ids: Long tensor [B] indexing training labels, or None if
                the scores cover all training rows in order.

        Returns:
            Scalar tensor with classification cross-entropy or absolute
            error on standardized regression targets.
        """
        values = self.values if row_ids is None else self.values[row_ids.to(self.values.device)]
        if self.kind == "MULTICLASS_CLASSIFICATION":
            return F.cross_entropy(logits, values)
        if self.kind == "BINARY_CLASSIFICATION":
            return F.binary_cross_entropy_with_logits(logits.squeeze(-1), values)
        return F.l1_loss(logits.squeeze(-1), values)

    def predictions(self, logits: torch.Tensor) -> np.ndarray:
        """Convert raw scores to predictions for RelBench.

        Args:
            logits: Float tensor [B, out_channels] of raw model outputs.

        Returns:
            A NumPy array of shape [B] for binary probabilities or regression
            in original units, or [B, num_classes] for multiclass probabilities.
        """
        if self.kind == "MULTICLASS_CLASSIFICATION":
            return logits.softmax(dim=-1).cpu().numpy()
        if self.kind == "BINARY_CLASSIFICATION":
            return logits.squeeze(-1).sigmoid().cpu().numpy()
        return logits.squeeze(-1).cpu().numpy() * self.scale + self.mean


def prepare_targets(kind: str, labels: np.ndarray, device: str | torch.device) -> Targets:
    """Encode labels using only the training rows of the current phase.

    Args:
        kind: "BINARY_CLASSIFICATION", "MULTICLASS_CLASSIFICATION" or "REGRESSION".
        labels: NumPy vector [T] of training labels in task row order.
        device: Torch device on which to store encoded labels.

    Returns:
        Targets holding the labels and fitted encoding or regression scaling.

    Raises:
        ValueError: For invalid labels, an unsupported task or too few classes.
    """
    if labels.size == 0 or pd.isna(labels).any():
        raise ValueError("Training needs nonempty task rows with labels")
    if kind == "REGRESSION":
        labels = labels.astype(np.float64)
        if not np.isfinite(labels).all():
            raise ValueError("Regression labels must be finite")
        # Fit the label scaling on the training rows of this phase only.
        mean, scale = float(labels.mean()), float(labels.std()) or 1.0
        values = torch.as_tensor((labels - mean) / scale, dtype=torch.float32, device=device)
        return Targets(kind, values, mean=mean, scale=scale)

    classes, encoded = np.unique(labels, return_inverse=True)
    if kind == "BINARY_CLASSIFICATION" and classes.size == 2:
        return Targets(kind, torch.as_tensor(encoded, dtype=torch.float32, device=device), classes)
    if kind == "MULTICLASS_CLASSIFICATION" and classes.size >= 2:
        return Targets(kind, torch.as_tensor(encoded, dtype=torch.long, device=device), classes)
    raise ValueError("Use a binary, multiclass, or regression task with labels for each class")


def task_metric(task: EntityTask, targets: Targets) -> Callable[[np.ndarray, np.ndarray], float]:
    """Choose the validation and test metric.

    Args:
        task: RelBench entity task with its metric definitions.
        targets: Training label encoding for the current phase.

    Returns:
        A function of true labels and predictions returning ROC AUC or nMAE.

    Raises:
        ValueError: If a regression task does not expose an nMAE metric.
    """
    if targets.kind == "REGRESSION":
        for metric in task.metrics:
            if metric.__name__ == "nmae":
                return metric
        raise ValueError("Use a regression task with the RelBench nmae metric")
    if targets.kind == "MULTICLASS_CLASSIFICATION":
        def roc_auc(true: np.ndarray, pred: np.ndarray) -> float:
            """Score labels [B] against probabilities [B, C] in class order."""
            if len(targets.classes) == 2:
                return roc_auc_score(true, pred[:, 1], labels=targets.classes)
            return roc_auc_score(true, pred, labels=targets.classes, multi_class="ovr")

        return roc_auc
    return binary_auc


@torch.no_grad()
def evaluate_predictor(
    model: torch.nn.Module, batches: Iterable[Batch], task: EntityTask,
    targets: Targets, eval_table: Table | None = None,
) -> float:
    """Evaluate a trained model in the original task row order.

    Args:
        model: Predictor returning raw scores.
        batches: Validation or test batches covering each task row once.
        task: Entity task used to score predictions.
        targets: Encoding fitted on this phase's training labels.
        eval_table: Validation table, or None to let RelBench score test rows.

    Returns:
        ROC AUC for classification or nMAE for regression.

    Raises:
        ValueError: If the requested metric is undefined.
    """
    model.eval()
    predictions, row_ids = [], []
    for batch in batches:
        logits = model(batch.x, batch.edge_groups, batch.target_ids)
        predictions.append(targets.predictions(logits))
        if batch.row_ids is not None:
            row_ids.append(batch.row_ids.numpy())

    prediction = np.concatenate(predictions)
    if row_ids:
        # RelBench expects predictions in the task table's original row order.
        prediction = prediction[np.concatenate(row_ids).argsort()]
    metric = task_metric(task, targets)
    scores = task.evaluate(prediction, eval_table, metrics=[metric])
    score = float(scores[metric.__name__])
    if not np.isfinite(score):
        raise ValueError(f"{metric.__name__} is undefined. Check the labels and predictions.")
    return score


def train_predictor(
    model: torch.nn.Module, batches: Iterable[Batch], targets: Targets, *,
    epochs: int, lr: float, validate: Callable[[], float] | None = None,
) -> tuple[int, float] | None:
    """Train in place with one Adam update per epoch over all training rows.

    Args:
        model: Predictor with trainable layers and a prediction head.
        batches: Reusable iterable covering all training rows once per epoch.
        targets: Training labels indexed by each batch's task row IDs.
        epochs: Positive number of passes over the training rows.
        lr: Adam learning rate.
        validate: Optional function returning validation ROC AUC or nMAE.

    Returns:
        With validation, restore the earliest best epoch and return its
        (one-based epoch, score). Without validation, keep the final model
        and return None.

    Raises:
        ValueError: If any training batch produces a nonfinite loss.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_rank = -float("inf")
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        for batch in batches:
            logits = model(batch.x, batch.edge_groups, batch.target_ids)
            loss = targets.loss(logits, batch.row_ids)
            if not torch.isfinite(loss):
                raise ValueError(f"Epoch {epoch}: training loss is not finite")
            # Accumulate the average loss over all task rows before stepping.
            (loss * (batch.target_ids.numel() / targets.values.numel())).backward()
        optimizer.step()

        if validate is not None:
            score = validate()
            rank = -score if targets.kind == "REGRESSION" else score
            if rank > best_rank:
                best_rank = rank
                best = (epoch, score, deepcopy(model.state_dict()))

    if best is not None:
        epoch, score, state = best
        model.load_state_dict(state)
        return epoch, score
