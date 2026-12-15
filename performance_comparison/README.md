# CAPRA benchmark

We evaluate CAPRA on 13 datasets with 5 splits each using the [scPerturBench](https://github.com/bm2-lab/scPerturBench) protocol.

Download the [datasets and GenePT embeddings](../README.md#data-collection) and place `datasets/` and `gene_embedding/` under `data/`. Run the commands from the repository root.

## Run CAPRA

```bash
python performance_comparison/scPerturBench/mycapra.py
```

## Evaluate predictions

### Common-DEGs

```bash
python performance_comparison/calDEG_genetic.py
```

`common_DEGs.tsv` reports the number of genes shared by the predicted and observed Top-*k* lists for *k* = 10, 20, 50, 100 and 200.

### Mean response and distribution metrics

`calPerformance_genetic.py` requires `pertpy` and evaluates `linearModel` by default. To evaluate CAPRA, set `methods = ['capra']` at the end of the script.

```bash
python performance_comparison/calPerformance_genetic.py
```

---

[Benchmark results](results/genetic_results.tsv) · [Wei et al., *Nature Methods* (2026)](https://doi.org/10.1038/s41592-025-02980-0) · [GNU GPL v3](LICENSE)
