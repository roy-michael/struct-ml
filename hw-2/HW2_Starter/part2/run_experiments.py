"""Run the four Part 2 models on the saved Part 1 embeddings."""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from relbench import load_dataset
from relbench.base import Dataset, EntityTask
from torch import nn

from part2.support.batches import Batch, make_batches
from part2.support.experiment_inputs import load_experiment_inputs
from part2.support.han import MetapathHAN
from part2.support.train_predictor import evaluate_predictor, prepare_targets, train_predictor


RUNS = ("mlp", "fk_mpnn", "metapath_rgcn", "han")
ModelBuilder = Callable[[str, int, int, int, dict[str, torch.Tensor]], nn.Module]


class _HANPredictor(nn.Module):
    """Connect the supplied HAN layer to the student's prediction head."""

    def __init__(self, han: MetapathHAN, head: nn.Module) -> None:
        """Register the encoder and head for supervised training.

        Args:
            han: HAN layer that returns node vectors and attention weights.
            head: PredictionHead accepting the output width of han.
        """
        super().__init__()
        self.han = han
        self.head = head

    def forward(self, x: torch.Tensor, edge_groups: dict[str, torch.Tensor],
                target_ids: torch.Tensor) -> torch.Tensor:
        """Apply HAN, ReLU and the prediction head.

        Args:
            x: Float tensor [N, input_width] of frozen node vectors.
            edge_groups: Meta-path names mapped to long [2, E] edge tensors.
            target_ids: Long tensor [B] of target node IDs for the task rows.

        Returns:
            Float tensor [B, out_channels] of raw scores in task row order.
        """
        updated, _ = self.han(x, edge_groups)
        return self.head(updated.relu(), target_ids)


@torch.no_grad()
def _rank_metapaths(model: _HANPredictor, batch: Batch) -> list[dict[str, str | float]]:
    """Rank the shared attention weights for Table 4.

    Args:
        model: HAN predictor restored to the best validation epoch.
        batch: Full validation graph with meta-path edges.

    Returns:
        Records with keys "metapath" and "weight", highest attention first.

    Raises:
        ValueError: If the entity table has missing or nonfinite attention.
    """
    model.eval()
    _, weights = model.han(batch.x, batch.edge_groups)
    if not weights or not torch.isfinite(torch.stack(list(weights.values()))).all():
        raise ValueError("HAN did not return finite attention weights for the target table")
    rows = [{"metapath": name, "weight": float(weight)} for name, weight in weights.items()]
    return sorted(rows, key=lambda row: row["weight"], reverse=True)


def run_experiments(
    dataset: Dataset, task: EntityTask, metapath_file: str | Path, embeddings_path: str | Path,
    model_builder: ModelBuilder, head_class: type[nn.Module], *, epochs: int = 30,
    hidden_channels: int = 32, lr: float = 0.01, seed: int = 42, device: str = "cpu",
    batch_size: int = 4,
) -> dict[str, object]:
    """Select each model's epoch on validation, then refit on train + validation.

    Args:
        dataset: HW1 dataset with validation and test cutoffs.
        task: Entity classification or regression task from this dataset.
        metapath_file: Unchanged metapaths.yaml used to train the Part 1 embeddings.
        embeddings_path: Matching part1_embeddings.pt with both frozen matrices.
        model_builder: Student build_model function for MLP, FK-MPNN and R-GCN.
        head_class: Student PredictionHead class to attach to HAN.
        epochs: Maximum training epochs for validation.
        hidden_channels: Hidden width of the layers and prediction head.
        lr: Adam learning rate.
        seed: Random seed reset before each fit.
        device: "cpu" or "cuda".
        batch_size: Maximum distinct target nodes per FK-MPNN or R-GCN batch.

    Returns:
        JSON-ready settings, row_mode, validation and test scores per model,
        selected epochs and HAN attention ranked on validation.

    Raises:
        ValueError: For invalid training settings or incompatible Part 1 inputs.
    """
    if epochs < 1 or hidden_channels < 1 or batch_size < 1 or not 0 < lr < float("inf"):
        raise ValueError("Use positive epochs, hidden width, batch size, and learning rate")

    rows = {run: {"run": run} for run in RUNS}
    kind = task.task_type.name
    for phase in load_experiment_inputs(dataset, task, metapath_file, embeddings_path):
        row_mode = phase.row_mode
        targets = prepare_targets(kind, phase.train_labels, device)
        in_channels = phase.embeddings.size(1)
        out_channels = targets.out_channels

        for run in RUNS:
            # Always create a fresh model, including for the final test.
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            if run == "han":
                han = MetapathHAN(phase.graph, phase.metapath_config, in_channels, hidden_channels)
                model = _HANPredictor(han, head_class(hidden_channels, hidden_channels, out_channels))
            else:
                model = model_builder(
                    run, in_channels, hidden_channels, out_channels, phase.metapath_edges
                )
            model = model.to(device)
            train_batches, eval_batches = make_batches(phase, run, device, batch_size)

            if phase.split == "val":
                def validate() -> float:
                    """Return the current validation ROC AUC or nMAE."""
                    return evaluate_predictor(model, eval_batches, task, targets, phase.eval_table)

                epoch, score = train_predictor(model, train_batches, targets, epochs=epochs, lr=lr,
                                               validate=validate)
                rows[run].update(best_epoch=epoch, val=score)
                if run == "han":
                    # train_predictor has restored HAN's best validation weights.
                    han_attention = _rank_metapaths(model, eval_batches[0])
            else:
                epoch = rows[run]["best_epoch"]
                train_predictor(model, train_batches, targets, epochs=epoch, lr=lr)
                score = evaluate_predictor(model, eval_batches, task, targets)
                rows[run]["test"] = score
            print(f"{run}: {phase.split}={score:.4f} at epoch {epoch}", flush=True)
        # Release the graph and cached subgraphs before loading the next cutoff.
        del train_batches, eval_batches, phase

    return {
        "task": task.name,
        "row_mode": row_mode,
        "metric": "nmae" if kind == "REGRESSION" else "roc_auc",
        "epochs": epochs,
        "hidden_channels": hidden_channels,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "results": list(rows.values()),
        "han_attention": han_attention,
    }


def main(model_builder: ModelBuilder | None = None,
         head_class: type[nn.Module] | None = None) -> None:
    """Run the CLI, print the report tables and save the Part 2 JSON.

    Args:
        model_builder: Optional build_model implementation. Defaults to the
            student implementation in part2.message_passing.
        head_class: PredictionHead class paired with a custom model_builder.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="HW1 dataset directory containing manifest.yaml")
    parser.add_argument("task", help="HW1 task name")
    parser.add_argument("metapaths", type=Path, help="The same metapaths.yaml used in Part 1")
    parser.add_argument("embeddings", type=Path, help="Matching part1_embeddings.pt")
    parser.add_argument("--output", type=Path, default=Path("part2_results.json"),
                        help="Results file (default: part2_results.json)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Maximum distinct target tuples per message-passing subgraph batch")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not (args.dataset / "manifest.yaml").is_file():
        parser.error("Point dataset to the output of HW1 prepare_data.py containing manifest.yaml.")
    output = args.output.resolve()
    if output in (args.embeddings.resolve(), args.metapaths.resolve()) or output.is_relative_to(args.dataset.resolve()):
        parser.error("Choose an output outside HW1 and separate from the two Part 1 inputs.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run with --device cpu.")
    if model_builder is None:
        from part2.message_passing import PredictionHead, build_model

        model_builder, head_class = build_model, PredictionHead

    torch.set_num_threads(2)
    dataset = load_dataset(args.dataset)
    results = run_experiments(
        dataset, dataset.load_task(args.task), args.metapaths, args.embeddings, model_builder, head_class,
        epochs=args.epochs, hidden_channels=args.hidden_channels, lr=args.lr, seed=args.seed,
        device=args.device, batch_size=args.batch_size,
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"\n| Run | Val {results['metric']} | Test {results['metric']} |")
    print("| --- | --- | --- |")
    for row in results["results"]:
        print(f"| {row['run']} | {row['val']:.4f} | {row['test']:.4f} |")
    print("\n| Meta-path | HAN attention weight |\n| --- | --- |")
    for row in results["han_attention"]:
        print(f"| {row['metapath']} | {row['weight']:.6f} |")


if __name__ == "__main__":
    main()
