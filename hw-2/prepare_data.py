from pathlib import Path
from relbench import load_dataset

hw1_dir = Path("../hw-1/output/").resolve()
task = load_dataset(hw1_dir).load_task("zone-damage")
out = Path("hw2_features").resolve()
if out.is_relative_to(hw1_dir):
    raise ValueError("Choose a feature folder outside the HW1 dataset.")
out.mkdir(exist_ok=True)

keys = [task.entity_col, task.time_col]
cols = ["purchase_count", "mean_price"]  # Replace with your numeric features.
if task.target_col in cols or set(keys) & set(cols):
    raise ValueError("List only the selected features in cols.")

frames = {"train": train_features, "val": val_features, "test": test_features}
for split, frame in frames.items():
    rows = frame[keys + cols].drop_duplicates()
    if rows.duplicated(keys).any():
        raise ValueError(f"{split} has conflicting values for the same entity and time.")
    rows.to_parquet(out / f"{split}.parquet", index=False)