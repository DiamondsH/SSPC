# Data Format

Each dataset directory must contain:

```text
TweetEmbeds.pt
TweetGraph.pt
dataforGCN_train.csv
dataforGCN_test.csv
pseudo_labels.csv
```

`TweetEmbeds.pt` is a node-feature tensor ordered as train nodes followed by test nodes.

`TweetGraph.pt` is a sparse graph tensor. The code uses `coalesce().indices()` as `edge_index` and `coalesce().values()` as edge weights.

`dataforGCN_train.csv` and `dataforGCN_test.csv` must contain `label` and `event`. They must also contain one id column among `mid`, `post_id`, or `image_id`.

`pseudo_labels.csv` must contain the same id column used by the test split plus:

```text
pseudo_label,confidence
```

Confidence is expected on a 0-100 scale in the CSV and is normalized to 0-1 by the loader.
