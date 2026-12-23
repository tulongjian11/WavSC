# Data layout

Because of repository size limits, this package includes only the Yeast data
used in the paper:

```text
dataset/yeast/yeast.graph
queryset/yeast/
TrueCardinalities/yeast/
```

The workload/test split is generated at runtime with the fixed seed; no split
manifest is distributed.

Other datasets can be added with the same layout:

```text
dataset/<name>/<name>.graph
queryset/<name>/
TrueCardinalities/<name>/
```

The query and true-cardinality trees must use matching relative file names.
