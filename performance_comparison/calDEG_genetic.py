"""Compute Common-DEGs from observed and predicted Welch rankings.

Run with python calDEG_genetic.py. Predictions follow the same directory
layout as calPerformance_genetic.py. Observed rankings are read from
CAPRA_DATA_ROOT/datasets. Predicted rankings are cached under
CAPRA_WORKSPACE_ROOT/computed_deg and scores are written to
CAPRA_RESULTS_ROOT/<dataset>/common_DEGs.tsv.
"""

import os, sys, warnings
from pathlib import Path
from multiprocessing import Pool
import pickle

SCRIPT_DIR = Path(__file__).resolve().parent
SCPERTURBENCH_DIR = SCRIPT_DIR / 'scPerturBench'

if str(SCPERTURBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCPERTURBENCH_DIR))

import anndata as ad
from anndata._io.specs import read_elem
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from tqdm import tqdm

from myUtil1 import DATASETS_ROOT, RESULTS_ROOT, WORKSPACE_ROOT, calDEG

warnings.filterwarnings('ignore')


def myPool(func, iterable, processes=4):
    tasks = list(iterable)
    if len(tasks) == 0:
        return []
    with Pool(processes=min(int(processes), len(tasks))) as pool:
        return list(tqdm(pool.imap(func, tasks), total=len(tasks)))


def canonical_condition(value):
    genes = [gene.strip() for gene in str(value).split('+') if gene.strip() not in {'', 'ctrl', 'control'}]
    return '+'.join(sorted(genes)) if genes else 'control'


def prediction_path(dataset, method, seed):
    """Use a single prediction directory for all splits of a dataset and method."""
    relative = Path(dataset) / 'hvg5000' / method
    directory = RESULTS_ROOT / relative
    if not directory.is_dir() and (DATASETS_ROOT / relative).is_dir():
        directory = DATASETS_ROOT / relative
    return directory / f'savedModels{seed}' / 'result.h5ad'


def f_calDEG(X):
    DataSet, method, seed, filein, shared_genes = X
    cache_dir = WORKSPACE_ROOT / 'computed_deg' / DataSet / 'hvg5000' / method / f'savedModels{seed}'
    fileout = cache_dir / 'DEG_imputed.pkl'
    info = filein.stat()
    source = dict(size=info.st_size, mtime_ns=info.st_mtime_ns, scanpy=sc.__version__,
                  protocol='welch_abs_t_inf_first_gene_order')

    adata = ad.read_h5ad(filein, backed='r')
    try:
        categories = adata.obs['Expcategory'].astype(str).to_numpy()
        perturbations = adata.obs['perturbation'].astype(str).map(canonical_condition).to_numpy()
        control = categories == 'control'
        imputed = categories == 'imputed'
        perturbations[control] = 'control'
        if not control.any() or not imputed.any() or np.any(perturbations[imputed] == 'control'):
            raise ValueError(f'Expected separate control and imputed populations in {filein}')

        ranks = {}
        if fileout.is_file():
            try:
                with fileout.open('rb') as fin:
                    ranks = pickle.load(fin)
            except ModuleNotFoundError:
                # Rebuild caches written with an incompatible NumPy version.
                pass
        if not ranks or next(iter(ranks.values())).attrs.get('caldeg_source') != source:
            rows = np.flatnonzero(control | imputed)
            selector = slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
            values = sparse.csr_matrix(adata.X[selector], dtype=np.float32)
            if not np.isfinite(values.data).all():
                raise ValueError(f'Nonfinite predicted or control expression in {filein}')
            pred = ad.AnnData(values,
                obs=pd.DataFrame({'perturbation': pd.Categorical(perturbations[rows])}, index=adata.obs_names[rows]),
                var=pd.DataFrame(index=adata.var_names.astype(str)))
            ranks = calDEG(adata=pred, return_dict=True)
            for perturb, frame in ranks.items():
                frame = frame.reindex(pred.var_names).sort_values('abs_scores', ascending=False, kind='stable')
                frame.attrs['caldeg_source'] = source
                ranks[perturb] = frame

            cache_dir.mkdir(parents=True, exist_ok=True)
            temporary = fileout.with_suffix(f'.{os.getpid()}.tmp')
            with temporary.open('wb') as fout:
                pickle.dump(ranks, fout, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(fileout)
    finally:
        adata.file.close()

    with (DATASETS_ROOT / DataSet / 'DEG_hvg5000.pkl').open('rb') as fin:
        true_ranks = {canonical_condition(perturb): frame.index.astype(str)
                      for perturb, frame in pickle.load(fin).items()}

    n_control = int(control.sum())
    n_imputed = pd.Series(perturbations[imputed]).value_counts()
    n_stimulated = pd.Series(perturbations[categories == 'stimulated']).value_counts()
    results = []
    for perturb in dict.fromkeys(perturbations[imputed]):
        if perturb not in n_stimulated:
            continue
        truth = true_ranks[perturb]
        predicted = ranks[perturb].index
        common = shared_genes.intersection(truth)
        if len(common) < max(numDEGs):
            raise ValueError(f'Insufficient shared genes for {DataSet}, split {seed}, {perturb}')
        truth = truth[truth.isin(common)]
        predicted = predicted[predicted.isin(common)]
        for numDEG in numDEGs:
            overlap = len(set(truth[:numDEG]).intersection(predicted[:numDEG]))
            results.append((overlap, 'deg_overlap', DataSet, method, perturb, numDEG,
                            n_control, int(n_imputed[perturb]), int(n_stimulated[perturb]), seed))
    return pd.DataFrame(results, columns=columns)


def ff_calDEG(DataSet):
    tasks = []
    for seed in seeds:
        paths = {method: prediction_path(DataSet, method, seed)
                 for method in dict.fromkeys(benchmark_methods + methods)}
        gene_sets = []
        for path in paths.values():
            if path.is_file():
                with h5py.File(path, 'r') as fin:
                    gene_sets.append(set(read_elem(fin['var']).index.astype(str)))
        if gene_sets:
            shared_genes = set.intersection(*gene_sets)
            tasks.extend((DataSet, method, seed, paths[method], shared_genes)
                         for method in methods if paths[method].is_file())

    results = myPool(f_calDEG, tasks, processes=processes)
    if results:
        fileout = RESULTS_ROOT / DataSet / 'common_DEGs.tsv'
        fileout.parent.mkdir(parents=True, exist_ok=True)
        dat = pd.concat(results, ignore_index=True)
        temporary = fileout.with_suffix(f'.{os.getpid()}.tmp')
        dat.to_csv(temporary, sep='\t', index=False)
        temporary.replace(fileout)


# For parallel evaluation, set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and NUMBA_NUM_THREADS to 1.

seeds = [1, 2, 3, 4, 5]
benchmark_methods = ['scGPT', 'GEARS', 'GenePert', 'scouter', 'capra']
methods = benchmark_methods.copy()
processes = 4
numDEGs = [10, 20, 50, 100, 200]

SinglePertDataSets = ['Adamson', 'Frangieh', 'TianActivation', 'TianInhibition', 'Replogle_exp7',
                     'Replogle_exp8', 'Papalexi', 'Replogle_RPE1essential', 'Replogle_K562essential']
CombPertDataSets = ['Norman', 'Wessels', 'Schmidt', 'Replogle_exp6']

columns = ['performance', 'metric', 'DataSet', 'method', 'perturb', 'DEG',
           'Ncontrol', 'Nimputed', 'Nstimulated', 'seed']

if __name__ == '__main__':
    for DataSet in tqdm(SinglePertDataSets + CombPertDataSets):
        ff_calDEG(DataSet)
