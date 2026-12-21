"""Read the separate HW2 export of the selected HW1 features."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from relbench.base import EntityTask, Table


def load_feature_rows(
    directory: str | Path, task: EntityTask, task_tables: dict[str, Table]
) -> dict[str, np.ndarray]:
    """Align one exported feature vector per entity and timestamp to the task rows.

    Args:
        directory: Separate folder containing train.parquet, val.parquet and test.parquet.
        task: HW1 task defining the entity ID, prediction time and target columns.
        task_tables: Original task tables keyed by split name.

    Returns:
        A float64 matrix of shape [task rows, features] per split. Repeated task
        keys reuse the same vector. All matrices follow the first file's column order.

    Raises:
        FileNotFoundError: A split has no feature export.
        ValueError: Keys, feature names or numeric values violate the export format.
    """
    keys = [task.entity_col, task.time_col]
    columns = None
    matrices = {}
    for split, table in task_tables.items():
        path = Path(directory) / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Export your selected HW1 features to a separate "
                "folder for HW2 and pass it with --features-dir. See README.md."
            )
        features = pd.read_parquet(path)
        rows = table.df[keys].copy()
        if not features.columns.is_unique:
            raise ValueError(f"{path}: feature column names must be unique")
        if not set(keys) <= set(features):
            raise ValueError(f"{path}: include both task key columns {keys}")
        if task.target_col in features:
            raise ValueError(
                f"{path}: export features without the label {task.target_col!r} "
                "to a separate folder. Leave the original HW1 task files unchanged."
            )
        selected = [name for name in features if name not in keys]
        if not selected:
            raise ValueError(f"{path}: include at least one numeric feature besides {keys}")
        if columns is None:
            columns = selected
        elif set(columns) != set(selected):
            raise ValueError(f"{path}: use the same feature columns across splits. "
                             f"Differences: {set(columns) ^ set(selected)}")
        invalid = [name for name in columns if not pd.api.types.is_numeric_dtype(features[name])]
        if invalid:
            raise ValueError(f"{path}: encode non-numeric features {invalid} using training data")

        features[task.time_col] = pd.to_datetime(features[task.time_col])
        rows[task.time_col] = pd.to_datetime(rows[task.time_col])
        if features[keys].isna().any().any() or rows.isna().any().any():
            raise ValueError(f"{path}: entity IDs and prediction times cannot be missing")
        exported = pd.MultiIndex.from_frame(features[keys])
        required = pd.MultiIndex.from_frame(rows)
        if not exported.is_unique:
            raise ValueError(f"{path}: export exactly one row per distinct {keys} pair")
        positions = exported.get_indexer(required)
        if (positions < 0).any():
            raise ValueError(f"{path}: some task rows have no matching feature row. Check {keys}.")
        if len(exported) != required.nunique():
            raise ValueError(f"{path}: found feature rows outside the {split} task split")
        values = features[columns].to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{path}: replace infinite feature values before exporting")
        matrices[split] = values[positions]
    return matrices
