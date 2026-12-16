# Reproducing the CAPRA benchmark

We evaluate CAPRA on 13 datasets with 5 splits each using the [scPerturBench](https://github.com/bm2-lab/scPerturBench) protocol.

Run all commands from the repository root.

## Data downloads

| Data | Source | Download |
| --- | --- | --- |
| Genetic perturbation datasets | [Figshare](https://doi.org/10.6084/m9.figshare.28147883) · [Zenodo](https://zenodo.org/records/14638780) | [Norman.h5ad.gz](https://zenodo.org/records/14638780/files/Norman.h5ad.gz?download=1) (example) |
| GenePT embeddings | [Zenodo](https://zenodo.org/records/10833191) | [GenePT ZIP](https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip?download=1) |

## Input files

Extract `GenePT_gene_protein_embedding_model_3_text.pickle` from the GenePT archive and save it as `data/gene_embedding/processed/genept_embeddings.pkl`.

For each dataset, follow scPerturBench to prepare the [expression matrix and splits](https://github.com/bm2-lab/scPerturBench/blob/main/Perturbation_generalization/Genetic/myGears.py) for seeds 1–5 and [compute the observed DEG rankings](https://github.com/bm2-lab/scPerturBench/blob/main/Perturbation_generalization/Genetic/myUtil1.py#L87-L111). The example below shows the prepared inputs for Norman.

```text
data/
├── datasets/
│   └── Norman/
│       ├── DEG_hvg5000.pkl
│       └── hvg5000/GEARS/data/train/
│           ├── perturb_processed.h5ad
│           └── splits/
│               ├── train_simulation_1_0.8.pkl
│               ├── train_simulation_1_0.8_subgroup.pkl
│               ├── train_simulation_2_0.8.pkl
│               ├── train_simulation_2_0.8_subgroup.pkl
│               ├── train_simulation_3_0.8.pkl
│               ├── train_simulation_3_0.8_subgroup.pkl
│               ├── train_simulation_4_0.8.pkl
│               ├── train_simulation_4_0.8_subgroup.pkl
│               ├── train_simulation_5_0.8.pkl
│               └── train_simulation_5_0.8_subgroup.pkl
└── gene_embedding/
    └── processed/
        └── genept_embeddings.pkl
```

## Run CAPRA

```bash
python reproducibility/scPerturBench/mycapra.py
```

## Evaluate predictions

### Common-DEGs

```bash
python reproducibility/calDEG_genetic.py
```

`common_DEGs.tsv` reports the number of genes shared by the predicted and observed Top-*k* lists for *k* = 10, 20, 50, 100 and 200.

### Mean response and distribution metrics

Create a separate Conda environment for evaluation with `pertpy`. We tested these versions on Linux with the CPU build of JAX. If you already have an environment named `calperform`, choose a new name in both the create and activate commands.

```bash
conda create -n calperform --override-channels -c conda-forge \
    python==3.13.11 pertpy==1.0.5 scanpy==1.12 anndata==0.12.9 mudata==0.3.2 \
    numpy==2.3.5 pandas==2.3.3 scipy==1.16.3 scikit-learn==1.8.0 statsmodels==0.14.6 tqdm==4.67.2 \
    ott-jax==0.6.0 jax==0.7.2 "jaxlib=0.7.2=cpu*" \
    numpyro==0.20.0 flax==0.10.4 optax==0.2.6 orbax-checkpoint==0.8.0
```

Activate the environment and run the evaluation from the repository root.

```bash
conda activate calperform
python reproducibility/calPerformance_genetic.py
```

## Output files

CAPRA saves predictions for each split. Each evaluation script writes one table per dataset.

```text
tmp/benchmark_results/Norman/
├── hvg5000/capra/
│   ├── savedModels1/result.h5ad
│   ├── savedModels2/result.h5ad
│   ├── savedModels3/result.h5ad
│   ├── savedModels4/result.h5ad
│   └── savedModels5/result.h5ad
├── common_DEGs.tsv
└── performance.tsv
```

---

[Benchmark results](results/genetic_results.tsv) · [Wei et al., *Nature Methods* (2026)](https://doi.org/10.1038/s41592-025-02980-0) · [GNU GPL v3](LICENSE)
