# CAPRA

### Control-Anchored Perturbation Residual Architecture

CAPRA predicts transcriptional responses to unseen single- and double-gene perturbations. It combines a sampled control state, a response anchor built from measured single-gene effects or GenePT neighbours, and a learned residual correction. A learned distribution decoder samples sparse single-cell expression profiles.

![CAPRA architecture](figures/fig1.png)

The model and its public API are implemented in `capra/`. See the manuscript's “Response anchors and model architecture” and “Training and conditional single-cell sampling” sections.

## Installation

CAPRA is used directly from the source checkout. The tested environment uses Ubuntu 20.04.6, Python 3.9.7 and PyTorch 2.3.0 with CUDA 11.8. Training uses a CUDA-capable NVIDIA GPU.

```bash
git clone https://github.com/zc-fang/CAPRA.git
cd CAPRA
conda create -n capra python=3.9.7 -y
conda activate capra
python -m pip install --upgrade pip
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m ipykernel install --user --name capra --display-name "Python (CAPRA)"
python -m notebook
```

Open [the measured Norman example](demo/demo_norman_subset.ipynb) or [the own-data example](demo/demo_own_data.ipynb), select **Python (CAPRA)**, and run all cells.

## Data collection

The files in `demo/data/` are small, processed demonstration assets committed for reproducibility. They are not a replacement for the original benchmark releases.

- **scPerturBench benchmark and data.** The benchmark protocol and dataset collection used for CAPRA comparisons are described by Wei et al., “Benchmarking algorithms for generalizable single-cell perturbation response prediction,” *Nature Methods* 23, 451–464 (2025), DOI [10.1038/s41592-025-02980-0](https://www.nature.com/articles/s41592-025-02980-0). The authors' benchmark data release is available at [Figshare, DOI 10.6084/m9.figshare.28147883](https://doi.org/10.6084/m9.figshare.28147883); this Figshare record is the download link for the scPerturBench datasets.
- **GenePT embeddings.** The demos use the gene-indexed vectors from Chen and Zou, “Simple and effective embedding model for single-cell biology built from ChatGPT,” *Nature Biomedical Engineering* 9, 483–493 (2024), DOI [10.1038/s41551-024-01284-6](https://www.nature.com/articles/s41551-024-01284-6). The embedding archive is available from [Zenodo, DOI 10.5281/zenodo.10833191](https://zenodo.org/doi/10.5281/zenodo.10833191); this Zenodo record is the download link for the GenePT data. The accompanying source code and processing notes are maintained at [yiqunchen/GenePT](https://github.com/yiqunchen/GenePT).

## Main API

Prepare an `AnnData` object with normalized `log1p` expression in `X` and unique gene-symbol `var_names`. Set `condition_key` and `perturbation_key` to the columns in `adata.obs` that hold the condition and perturbation labels; use the same column name for both if your data has one label column. The GenePT table is indexed by gene symbol.

```python
import sys
from pathlib import Path
import anndata as ad

sys.path.insert(0, str(Path("capra").resolve()))
from frame import CAPRA, CAPRAData, load_gene_embedding_table

condition_key = "condition"       # adata.obs column for condition labels
perturbation_key = "perturbation"  # adata.obs column for perturbation labels
adata = ad.read_h5ad("your_processed_data.h5ad")
embeddings = load_gene_embedding_table("your_genept_embeddings.pkl")

data = CAPRAData(
    adata=adata, embedding_table=embeddings,
    condition_key=condition_key, perturbation_key=perturbation_key,
)
data.setup()
data.split(split_strategy="auto", random_state=1)
data.compute_deg(method="t-test")
data.prepare()

model = CAPRA(data)
model.train(
    output_dir="results", run_name="capra", n_epochs=80,
    min_epochs=20, seed=24, accelerator="gpu"
)
predictions = model.predict(
    pert_list=data.splits["test"][:3], n_pred=100,
    anchor_summary_path=Path("results") / "anchor.txt",
    distribution_decoder=True,
)
```

## License

The original CAPRA model code is available under the [MIT license](LICENSE).
