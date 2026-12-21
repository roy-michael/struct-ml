"""Plot a sample of validation embeddings, colored by the task label."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.manifold import TSNE


def plot_val_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    path: str | Path,
    seed: int,
    *,
    regression: bool = False,
    max_rows: int = 5000,
) -> int:
    """Save a reproducible two-dimensional t-SNE plot of validation embeddings.

    If all sampled vectors are identical, show the overlap and label the plot
    to explain why t-SNE was skipped.

    Args:
        embeddings: Numeric array [rows, embedding_dim] in validation row order.
        labels: Array [rows] of class labels or continuous targets in that order.
        path: Output image path, usually validation_tsne.png.
        seed: Random seed for sampling validation rows and fitting t-SNE.
        regression: Use target quartiles, falling back to equal-width bins if needed.
        max_rows: Maximum number of rows to select without replacement.

    Returns:
        Number of validation rows plotted.

    Raises:
        ValueError: Input rows do not align or fewer than two rows are available.
    """
    if embeddings.ndim != 2 or labels.shape != (len(embeddings),):
        raise ValueError("Provide one validation label per embedding row")
    size = min(len(labels), max_rows)
    if size < 2:
        raise ValueError("t-SNE needs at least two validation rows")
    rows = np.random.default_rng(seed).choice(len(labels), size=size, replace=False)
    sample = embeddings[rows]
    # If all rows coincide, show the overlap explicitly. PCA cannot initialize t-SNE.
    identical = (sample == sample[0]).all()
    if identical:
        points = np.zeros((size, 2))
    else:
        points = TSNE(n_components=2, perplexity=min(30, size - 1),
                      init="pca" if sample.shape[1] >= 2 else "random",
                      random_state=seed).fit_transform(sample)
    figure = Figure(figsize=(6.6, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    sampled_labels = labels[rows]
    prefix = "Label"
    if regression:
        cuts = np.unique(np.quantile(labels, [0.25, 0.50, 0.75]))
        cuts = cuts[(cuts > labels.min()) & (cuts < labels.max())]
        bins = np.searchsorted(cuts, sampled_labels, side="left") + 1
        # Ties can put every plotted target in one bin despite different values.
        low, high = sampled_labels.min(), sampled_labels.max()
        if low < high and bins.min() == bins.max():
            cuts = np.linspace(low, high, 5)[1:-1]
            bins = np.searchsorted(cuts, sampled_labels, side="left") + 1
        sampled_labels = bins
        prefix = "Target bin"
    markers = ("o", "^", "s", "D", "v", "P", "X")
    for i, label in enumerate(np.unique(sampled_labels)):
        selected = sampled_labels == label
        axes.scatter(*points[selected].T, s=19, alpha=0.55, marker=markers[i % len(markers)],
                     label=f"{prefix} {label} (n={np.count_nonzero(selected)})", linewidths=0)
    if identical:
        axes.set(title="All sampled validation vectors are identical (t-SNE skipped)")
        axes.set_axis_off()
    else:
        axes.set(title="Validation embeddings",
                 xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    axes.legend(frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=160)
    return size
