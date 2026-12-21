# HW2 · Tuple embeddings and message passing

Run all commands from the folder containing `part1/` and `part2/`. **Edit only these three starter files.** Keep the supplied signatures. See the docstrings for input types, shapes and return values.

| Edit | Your task |
| --- | --- |
| [metapaths.yaml](metapaths.yaml) | Replace the example with 2–5 named meta-paths and your chosen weights. |
| [part1/weightedpath_2vec.py](part1/weightedpath_2vec.py) | Complete the six methods of `WeightedPath2Vec`. |
| [part2/message_passing.py](part2/message_passing.py) | Complete the seven methods and functions for the layer, head and model setup. |

Write your own reproduction script or notebook and report. We supply tuning, training, evaluation and the HAN layer.

## 1. Set up Python

Use a fresh Python 3.11 or 3.12 environment. For CPU on Linux or Windows, run

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r part1/support/requirements.txt --only-binary=torch-cluster -f "https://data.pyg.org/whl/torch-2.7.0+cpu.html"
```

On macOS use `python -m pip install torch==2.7.1` for the first command. The second uses PyG wheels for PyTorch 2.7. The Node2Vec constructor needs `torch-cluster` for non-unit p or q.

**Compatibility with HW1.** Some HW1 dependencies (e.g., Featuretools and Woodwork) may conflict with the HW2 environment. If this happens, use your HW1 environment to generate and export your features, then use the HW2 environment to run the experiments. In your reproduction script or notebook, explain how to run each stage and which environment to use.

## 2. Prepare the data

Replace `/path/to/hw1-dataset` with the output folder of your HW1 `prepare_data.py`. It contains `manifest.yaml`, `db/` and `tasks/YOUR_TASK/`. Replace `YOUR_TASK` with your task name. Leave HW1 files and splits unchanged.

### Export your selected features

**This export is an HW2 step.** Reuse the manual, automatic or combined Deep Feature Synthesis features that performed best on HW1 validation. Rerun your feature code if needed. Skip XGBoost.

Adapt this example in your reproduction script. The three DataFrames come from your HW1 code. Each must include the task's ID and prediction time. If needed, attach those keys from the matching task rows before reordering. Replace the example feature names.

```python
from pathlib import Path
from relbench import load_dataset

hw1_dir = Path("/path/to/hw1-dataset").resolve()
task = load_dataset(hw1_dir).load_task("YOUR_TASK")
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
```

Keep distinct prediction times for repeated entities. Export the same numeric features across splits. Labels stay in the original task files. Fit any encoding on training data and reuse it on validation and test. For example, `OneHotEncoder(handle_unknown="ignore")` maps an unseen category to zeros in that feature's columns.

## 3. Part 1 · Guiding random walks with meta-paths

Follow [part1/README.md](part1/README.md) for the sampling rules, the single command that runs both experiments, and the outputs for Tables 1–2 and Figures 1–2. Run the command from this folder. Then return here for Part 2.

## 4. Part 2 · Train the predictors

Use the same layer class for the two-layer FK-MPNN and one-layer meta-path R-GCN. Use bias-free linear maps for the node and each group. Within a layer you may loop over edge types (groups). Batch all nodes and edges. The MLP skips message passing. HAN uses your prediction head.

Reuse the unchanged `metapaths.yaml` and the `part1_embeddings.pt` from Experiment 1. This file contains the embeddings trained with your chosen weights, even if a different strategy scored higher. Part 2 does not need `p_q.yaml`. All four models use frozen vectors without HW1 features.

```sh
python -m part2.run_experiments /path/to/hw1-dataset YOUR_TASK metapaths.yaml part1_embeddings.pt
```

In `part2_results.json`, use `results` for Table 3. Each model trains for up to 30 epochs. Validation selects the best epoch, then the script refits on train + validation for that many epochs. For Table 4, list each meta-path name and its validation attention weight from `han_attention` in descending order. In your written answer, compare this ranking with your chosen weights and the individual meta-path scores from Table 1.

### Embedding lookup in both parts

Both JSON files record `row_mode`. In `direct` mode each row looks up its entity in the cutoff graph. If any validation or test entity is missing at its cutoff, `neighbor_mean` mode applies to every row in both parts. It averages distinct one-hop FK neighbors already in the snapshot and linked by prediction time. Empty neighborhoods yield a zero vector. A training row’s vector can reflect events after its prediction time. Keep the supplied cutoffs and discuss this risk in the temporal leakage question.

## 5. If time or memory is limited

- For a quick check, add `--epochs 1 --walks-per-node 2` to Part 1. For report runs, prefer the defaults. If needed, reduce walks per node first, then epochs. Keep multiple epochs for the curves and all 16 p,q combinations.
- For FK-MPNN and R-GCN memory, decrease Part 2 `--batch-size` from 4 to 1. It counts distinct targets. HAN and the MLP use full batches. For time, reduce Part 2 `--epochs`.
- If sampling is necessary, use one reproducible, FK-consistent copy of the HW1 data and matching task and feature rows throughout. After sampling, reindex primary keys consecutively from 0 in row order if necessary, and update all corresponding foreign keys, task entity IDs and feature entity IDs consistently. Preserve temporal splits and class coverage. Record all reductions in your report. Rerunning commands replaces the generated files in the working directory.

## 6. Submit six files

- `part1/weightedpath_2vec.py` and `part2/message_passing.py`
- `metapaths.yaml`, `tuning_log.csv` and `report.pdf` (up to five pages)
- One top-level `run_hw2.py` or `run_hw2.ipynb` that regenerates features, results and figures from HW1. Include your HW1 feature-generation logic or import your HW1 submission with clear setup instructions.

Keep `p_q.yaml`, the generated feature files, JSON and embeddings locally.
