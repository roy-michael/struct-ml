# Part 1 · Guiding random walks with meta-paths

First follow the [setup and HW1 feature export instructions](../README.md). Run all commands from the folder containing `part1/`, `part2/` and `metapaths.yaml`.

## Prepare your sampler

1. Edit [metapaths.yaml](../metapaths.yaml). Choose 2–5 uniquely named meta-paths of 1–6 hops, each starting at the entity table. Put the FK column (`table.column`) between consecutive tables. For self-references, use `:forward` toward the referenced row or `:reverse` toward rows that reference it.
2. Give each meta-path a nonnegative weight. The weights must sum to 1 and must not all be equal. Leave `p` and `q` out of this file.
3. Complete the six methods of `WeightedPath2Vec` in [weightedpath_2vec.py](weightedpath_2vec.py). Use batched tensors and write your own sampler. Loop only over meta-paths and hops.

Draw a meta-path independently for each walk and follow it once. Include every pair of valid positions `i < j`. For example, `C1 → T1 → A1` gives `(C1,T1)`, `(C1,A1)` and `(T1,A1)`. Keep repeated visits and valid prefixes. Exclude padding. Give each pair equal weight, regardless of walk length. PyG’s `context_size=2` describes the two IDs in each pair.

For each positive pair `(u,v)`, keep `u` and replace `v` with nodes drawn uniformly with replacement from its table. For the wildcard baseline, draw from all real nodes.

## Run both experiments

Replace the dataset path and task name with yours. Pass the folder containing your three feature files to `--features-dir`.

```sh
python -m part1.run_experiments /path/to/hw1-dataset YOUR_TASK metapaths.yaml --features-dir hw2_features
```

The script tests all 16 ordered pairs of `p` and `q` from `{0.25, 0.5, 1, 2}` with your weights fixed. Each trial uses 32-dimensional embeddings, one epoch and no HW1 features. The script maximizes validation ROC AUC for classification or minimizes validation nMAE for regression. It keeps the first pair in a tie. Report the selected values from `p_q.yaml` and your weights from `metapaths.yaml`. Submit the 16 scores in `tuning_log.csv`.

### Experiment 1 · Comparing walk strategies

The full runs use the selected `p` and `q`. Defaults are 64 dimensions, 5 epochs, 10 walks per start, 5 negatives per positive pair and SparseAdam at a learning rate of 0.01.

| Report item | Where to find it |
| --- | --- |
| Table 1 | Use `results` in `results.json`. Report validation and test scores for `plain_node2vec` (four wildcard hops), each `only_<name>` run, `uniform` and `chosen`. |
| Figure 1 | Include `validation_tsne.png`. The script plots the validation embeddings from the `chosen` run, colored by class or regression target bin. |
| Figure 2 | Find the entry with `model` equal to `chosen` in `results`. Use its `val_curve` to plot the three quantities below against `epoch`. |

| Task | Embedding training loss | Predictor validation loss | Validation metric |
| --- | --- | --- | --- |
| Classification | `skipgram_loss` | `log_loss` | `roc_auc` |
| Regression | `skipgram_loss` | `mae` | `nmae` |

After each embedding epoch, the script refits the predictor on training rows using embeddings alone. Inspect the loss curves for all full runs and flag any that appear not to have converged. Include only the three plots for `chosen`.

### Experiment 2 · Comparing input representations

For **Table 2**, use `feature_comparison` in `results.json`. Compare HW1 features alone, embeddings alone and their concatenation. Both experiments use logistic regression for classification or Ridge for regression.

Experiment 2 reuses the `chosen` embeddings. Its `embeddings_only` scores match the `chosen` row in Table 1 exactly. No additional embedding training is needed.

Keep `part1_embeddings.pt` and the unchanged `metapaths.yaml` for [Part 2 in the main README](../README.md), even if another walk strategy performed better.
