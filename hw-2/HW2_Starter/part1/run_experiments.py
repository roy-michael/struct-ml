"""Tune p and q, compare walk strategies, then compare predictor inputs on your HW1 task."""

import argparse
import json
import random
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from relbench import load_dataset
from relbench.base import Dataset, EntityTask, Table
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from part1.support.metapaths import GRID_VALUES, Metapath, MetapathConfig, load_metapaths
from part1.support.task_rows import choose_row_mode, map_task_rows
from part1.support.feature_inputs import load_feature_rows
from part1.support.train_embedding import train_embedding
from part1.support.walk_graph import WalkGraph, build_graph


def _check_phase(graph: WalkGraph, task: EntityTask, table: Table, split: str) -> None:
    """Raise ValueError if a split is empty or a prediction predates the cutoff.

    Args:
        graph: Graph restricted to the phase cutoff.
        task: Task defining the prediction timestamp column.
        table: Validation or test rows.
        split: Name for diagnostics.
    """
    times = pd.to_datetime(table.df[task.time_col])
    if times.empty or times.isna().any() or times.min() < graph.snapshot.cutoff:
        raise ValueError(f"{split}: use a graph snapshot at or before every prediction date")


def evaluate_downstream(task: EntityTask, train_x: np.ndarray | torch.Tensor,
                        train_labels: np.ndarray, eval_x: np.ndarray | torch.Tensor,
                        eval_table: Table | None = None) -> dict[str, float]:
    """Fit the same downstream predictor for each representation comparison.

    Args:
        task: HW1 classification or regression task.
        train_x: Numeric matrix [training rows, features] on CPU.
        train_labels: Targets [training rows] in the same order.
        eval_x: Numeric matrix [evaluation rows, features] in task order.
        eval_table: Validation table with labels, or None for RelBench test scoring.

    Returns:
        ROC AUC and validation log loss for classification, or nMAE and MAE
        for regression. Median imputation and scaling use the fit rows only.
    """
    # Learn preprocessing on the same rows used to fit the predictor.
    kind = task.task_type.name
    estimator = Ridge() if kind == "REGRESSION" else LogisticRegression(max_iter=500)
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), estimator)
    model.fit(train_x, train_labels)
    if kind == "REGRESSION":
        prediction = model.predict(eval_x)

        def mae(true: np.ndarray, pred: np.ndarray) -> float:
            """Return mean absolute error for aligned targets and predictions."""
            return float(mean_absolute_error(true, pred))

        metrics = [*task.metrics, mae]
    else:
        probabilities = model.predict_proba(eval_x)
        prediction = probabilities[:, 1] if kind == "BINARY_CLASSIFICATION" else probabilities
        metrics = task.metrics
        if kind == "MULTICLASS_CLASSIFICATION":
            def roc_auc(true: np.ndarray, pred: np.ndarray) -> float:
                """Score [rows, classes] probabilities, including two-class tasks."""
                if len(estimator.classes_) == 2:
                    return float(roc_auc_score(true, pred[:, 1], labels=estimator.classes_))
                return float(roc_auc_score(true, pred, labels=estimator.classes_, multi_class="ovr"))

            metrics = [roc_auc]
    scores = {name: float(value) for name, value in
              task.evaluate(prediction, eval_table, metrics=metrics).items()}
    if eval_table is not None and kind != "REGRESSION":
        scores["log_loss"] = float(log_loss(eval_table.df[task.target_col], probabilities,
                                            labels=estimator.classes_))
    for name, score in scores.items():
        if not np.isfinite(score):
            split = "Test" if eval_table is None else "Validation"
            raise ValueError(f"{split} {name} is undefined. Check the labels and predictions.")
    return scores


def _fit(model_class: type[torch.nn.Module], graph: WalkGraph, config: MetapathConfig,
         seed: int, *, width: int, epochs: int, walks_per_node: int,
         on_epoch: Callable[[int, torch.Tensor, float], None] | None = None) -> torch.Tensor:
    """Fit a fresh model for a single graph cutoff and walk strategy.

    Args:
        model_class: WeightedPath2Vec or a compatible implementation.
        graph: Structure-only snapshot for the phase.
        config: Meta-paths, probabilities and current p and q.
        seed: Random seed reset before each fit.
        width: Embedding dimension.
        epochs: Number of complete passes over starting nodes.
        walks_per_node: Walks per start per epoch.
        on_epoch: Optional callback receiving epoch, real node vectors and loss.

    Returns:
        Finite CPU float tensor [graph.num_nodes, width], excluding padding.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    model = model_class(graph, config, embedding_dim=width, walks_per_node=walks_per_node)
    # Keep the seeded initialization small relative to the training updates.
    with torch.no_grad():
        model.embedding.weight.mul_(0.01)
    embeddings, _ = train_embedding(model, epochs=epochs, on_epoch=on_epoch)
    if embeddings.shape != (graph.num_nodes, width) or not torch.isfinite(embeddings).all():
        raise ValueError("Expected one finite vector per graph node")
    return embeddings


def _embedding_output(graph: WalkGraph, embeddings: torch.Tensor) -> dict[str, object]:
    """Bundle a [nodes, width] matrix with its cutoff and node order for Part 2.

    Args:
        graph: Graph whose node IDs index the tensor.
        embeddings: Final frozen vectors of all real graph nodes.

    Returns:
        Dictionary of weights and alignment metadata for one phase.
    """
    snapshot = graph.snapshot
    return {
        "cutoff": snapshot.cutoff.isoformat(),
        "embeddings": embeddings,
        "offsets": snapshot.offsets,
        "node_keys": {table: keys.tolist() for table, keys in snapshot.node_ids.items()},
    }


def run_experiments(
    dataset: Dataset, task: EntityTask, metapath_file: str | Path, model_class: type[torch.nn.Module],
    *, features_dir: str | Path, seed: int = 42, epochs: int = 5, walks_per_node: int = 10,
    tsne_path: str | Path | None = None, embeddings_path: str | Path | None = None,
    tuning_log: str | Path | None = None, p_q_output: str | Path | None = None,
) -> dict[str, object]:
    """Select p and q on validation, then produce the Part 1 comparisons.

    Args:
        dataset: HW1 dataset defining both cutoffs.
        task: Original prediction task with temporal splits.
        metapath_file: Read-only metapaths.yaml with student-chosen weights.
        model_class: Student implementation of WeightedPath2Vec.
        features_dir: Separate HW2 folder containing the three feature exports.
        seed: Random seed for the fits and validation plot.
        epochs: Epochs per full fit. Grid fits always use one.
        walks_per_node: Walks per entity for every strategy, including the grid.
        tsne_path: Optional file for the chosen-weight validation plot.
        embeddings_path: Optional file for the two chosen-weight matrices.
        tuning_log: Optional CSV to save when all tuning trials finish.
        p_q_output: Optional YAML to save the selected p and q after tuning.

    Returns:
        JSON-ready run metadata, all 16 grid records, the selected trial,
        validation curves and both report tables.
    """
    kind = task.task_type.name
    if kind not in {"BINARY_CLASSIFICATION", "MULTICLASS_CLASSIFICATION", "REGRESSION"}:
        raise ValueError("Use an HW1 entity classification or regression task")
    regression = kind == "REGRESSION"
    metric = "nmae" if regression else "roc_auc"
    timer = perf_counter()
    db = task.get_db(upto_test_timestamp=False)
    task_tables = {split: task.get_table(split) for split in ("train", "val", "test")}
    train, val, test = task_tables.values()
    features = load_feature_rows(features_dir, task, task_tables)
    row_mode = choose_row_mode(dataset, db, task, task_tables)
    labels = train.df[task.target_col].to_numpy()
    val_graph = build_graph(db, cutoff=dataset.val_timestamp)
    _check_phase(val_graph, task, val, "validation")
    train_rows, val_rows = [map_task_rows(val_graph, db, task, table.df, row_mode)
                            for table in (train, val)]
    config = load_metapaths(metapath_file, val_graph)
    if config.entity_table != task.entity_table:
        raise ValueError("The meta-paths must start at the task's entity table")

    def validation_curve() -> tuple[list[dict], Callable]:
        """Return a fresh list of per-epoch metrics and the callback that fills it."""
        curve = []

        def validate(epoch: int, embeddings: torch.Tensor, loss: float) -> None:
            """Record epoch number, validation metrics and mean skip-gram loss."""
            scores = evaluate_downstream(task, train_rows.vectors(embeddings), labels,
                                         val_rows.vectors(embeddings), val)
            curve.append({"epoch": epoch, "skipgram_loss": loss, **scores})

        return curve, validate

    # Only p and q vary. In a tie, keep the first pair in the displayed order.
    print(f"Tuning p and q with fixed meta-path weights (validation {metric})", flush=True)
    log = []
    best = None
    for trial, (p, q) in enumerate(product(GRID_VALUES, repeat=2), 1):
        candidate = replace(config, p=p, q=q)
        curve, validate = validation_curve()
        _fit(model_class, val_graph, candidate, seed, width=32, epochs=1,
             walks_per_node=walks_per_node, on_epoch=validate)
        score = curve[-1][metric]
        rank = -score if regression else score
        log.append({"trial": trial, "p": p, "q": q, **curve[-1]})
        if best is None or rank > best[0]:
            best = rank, candidate, trial
    _, chosen, selected_trial = best
    if tuning_log is not None:
        pd.DataFrame(log).to_csv(tuning_log, index=False)
    if p_q_output is not None:
        best_pair = {"p": chosen.p, "q": chosen.q}
        Path(p_q_output).write_text(yaml.safe_dump(best_pair, sort_keys=False), encoding="utf-8")
    print(f"Selected p={chosen.p}, q={chosen.q} from {len(log)} validation runs.", flush=True)

    print(f"\nExperiment 1 - Comparing Walk Strategies (Table 1, {metric})", flush=True)
    uniform = tuple(replace(m, weight=1 / len(chosen.metapaths)) for m in chosen.metapaths)
    comparisons = [
        ("plain_node2vec", replace(chosen, metapaths=(Metapath("wildcard", 1.0, ("*",) * 4),))),
        *((f"only_{m.name}", replace(chosen, metapaths=(replace(m, weight=1.0),)))
          for m in chosen.metapaths),
        ("uniform", replace(chosen, metapaths=uniform)),
        ("chosen", chosen),
    ]
    test_graph = build_graph(db, cutoff=dataset.test_timestamp)
    _check_phase(test_graph, task, test, "test")
    refit_rows = map_task_rows(test_graph, db, task, pd.concat([train.df, val.df]), row_mode)
    test_labels = np.concatenate([labels, val.df[task.target_col].to_numpy()])
    test_rows = map_task_rows(test_graph, db, task, test.df, row_mode)
    results = []
    extra_results = {}
    for name, settings in comparisons:
        curve, validate = validation_curve()
        val_embeddings = _fit(model_class, val_graph, settings, seed, width=64, epochs=epochs,
                              walks_per_node=walks_per_node, on_epoch=validate)
        # The test phase trains new embeddings and a new downstream model.
        test_embeddings = _fit(model_class, test_graph, settings, seed, width=64, epochs=epochs,
                               walks_per_node=walks_per_node)
        score = evaluate_downstream(task, refit_rows.vectors(test_embeddings), test_labels,
                                    test_rows.vectors(test_embeddings))
        report_metrics = (metric, "mae") if regression else (metric,)
        result = {"model": name, "val_curve": curve,
                  **{f"val_{m}": curve[-1][m] for m in report_metrics},
                  **{f"test_{m}": score[m] for m in report_metrics}}
        results.append(result)
        print(f"{name}: val={result[f'val_{metric}']:.4f}, test={result[f'test_{metric}']:.4f}", flush=True)
        if name == "chosen":
            print(f"\nExperiment 2 - Comparing Input Representations (Table 2, {metric})", flush=True)
            # Reuse the chosen run and its embeddings-only scores from Table 1.
            train_features, val_features, test_features = [features[key] for key in ("train", "val", "test")]
            refit_features = np.concatenate((train_features, val_features))

            def feature_scores(label: str, val_train: np.ndarray, val_eval: np.ndarray,
                               test_train: np.ndarray, test_eval: np.ndarray) -> dict[str, str | float]:
                """Score two aligned pairs of fit/evaluation matrices for one labeled Table 2 row."""
                val_scores = evaluate_downstream(task, val_train, labels, val_eval, val)
                test_scores = evaluate_downstream(task, test_train, test_labels, test_eval)
                return {"model": label, **{f"val_{m}": val_scores[m] for m in report_metrics},
                        **{f"test_{m}": test_scores[m] for m in report_metrics}}

            extra_results["feature_source"] = "Selected HW1 feature export"
            extra_results["feature_comparison"] = [
                feature_scores("features_only", train_features, val_features, refit_features, test_features),
                {key: value for key, value in result.items() if key != "val_curve"} | {"model": "embeddings_only"},
                feature_scores(
                    "features_plus_embeddings",
                    np.column_stack((train_features, train_rows.vectors(val_embeddings))),
                    np.column_stack((val_features, val_rows.vectors(val_embeddings))),
                    np.column_stack((refit_features, refit_rows.vectors(test_embeddings))),
                    np.column_stack((test_features, test_rows.vectors(test_embeddings))),
                ),
            ]
            for row in extra_results["feature_comparison"]:
                print(f"{row['model']}: val={row[f'val_{metric}']:.4f}, test={row[f'test_{metric}']:.4f}",
                      flush=True)
        if name == "chosen" and tsne_path is not None:
            from part1.support.embedding_plot import plot_val_embeddings

            extra_results["tsne_rows"] = plot_val_embeddings(
                val_rows.vectors(val_embeddings).numpy(), val.df[task.target_col].to_numpy(), tsne_path, seed,
                regression=regression,
            )

        if name == "chosen" and embeddings_path is not None:
            path = Path(embeddings_path)
            # Write both matrices together so Part 2 always gets a matched pair.
            with TemporaryDirectory(dir=path.parent) as directory:
                temporary_path = Path(directory) / path.name
                torch.save({
                    "task": task.name,
                    "row_mode": row_mode,
                    "metapath_fingerprint": chosen.fingerprint(),
                    "val": _embedding_output(val_graph, val_embeddings),
                    "test": _embedding_output(test_graph, test_embeddings),
                }, temporary_path)
                temporary_path.replace(path)

    return {
        "task": task.name,
        "seed": seed,
        "epochs": epochs,
        "walks_per_node": walks_per_node,
        "task_rows": {split: len(table.df) for split, table in zip(("train", "val", "test"), (train, val, test))},
        "tuples": {"val": val_graph.num_nodes, "test": test_graph.num_nodes},
        "cutoffs": {"val": str(val_graph.snapshot.cutoff), "test": str(test_graph.snapshot.cutoff)},
        "row_mode": row_mode,
        "metapaths": [m.name for m in chosen.metapaths],
        "p": chosen.p,
        "q": chosen.q,
        "tuning": log,
        "selected_trial": selected_trial,
        "metric": metric,
        "results": results,
        **extra_results,
        "seconds": perf_counter() - timer,
    }


def main(model_class: type[torch.nn.Module] | None = None) -> None:
    """Run Part 1 and write the report data and Part 2 inputs.

    Args:
        model_class: Optional replacement for the student's WeightedPath2Vec class.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="HW1 dataset folder containing manifest.yaml")
    parser.add_argument("task", help="HW1 task name")
    parser.add_argument("metapaths", type=Path, help="Read-only metapaths.yaml with your fixed weights")
    parser.add_argument("--features-dir", type=Path, required=True, help="Separate HW2 feature folder")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--walks-per-node", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--tsne", type=Path, default=Path("validation_tsne.png"))
    parser.add_argument("--tuning-log", type=Path, default=Path("tuning_log.csv"))
    parser.add_argument("--p-q-output", type=Path, default=Path("p_q.yaml"),
                        help="Save only the selected p and q (default: p_q.yaml)")
    parser.add_argument("--embeddings-output", type=Path, default=Path("part1_embeddings.pt"))
    args = parser.parse_args()
    if min(args.epochs, args.walks_per_node) < 1:
        parser.error("Use positive values for epochs and walks per node")
    if not (args.dataset / "manifest.yaml").is_file():
        parser.error("Point dataset to the output of HW1 prepare_data.py containing manifest.yaml.")
    outputs = (args.output, args.tsne, args.tuning_log, args.p_q_output, args.embeddings_output)
    paths = {file.resolve() for file in outputs}
    if len(paths) != len(outputs) or args.metapaths.resolve() in paths:
        parser.error("Give each output its own path and keep the input YAML separate.")
    if any(path.is_relative_to(args.dataset.resolve()) for path in paths):
        parser.error("Save the HW2 outputs outside the original HW1 dataset.")
    for file in outputs:
        file.parent.mkdir(parents=True, exist_ok=True)
    if model_class is None:
        from part1.weightedpath_2vec import WeightedPath2Vec
        model_class = WeightedPath2Vec
    torch.set_num_threads(2)
    dataset = load_dataset(args.dataset)
    results = run_experiments(
        dataset, dataset.load_task(args.task), args.metapaths, model_class,
        epochs=args.epochs, walks_per_node=args.walks_per_node, seed=args.seed,
        features_dir=args.features_dir, tsne_path=args.tsne, embeddings_path=args.embeddings_output,
        tuning_log=args.tuning_log, p_q_output=args.p_q_output,
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Part 1 runtime: {results['seconds']:.1f}s")


if __name__ == "__main__":
    main()
