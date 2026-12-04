import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))

import re
import os
import random
import warnings
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import issparse
import torch
import anndata as ad
import scanpy as sc
import squidpy as sq
import harmonypy as hm

from sklearn.decomposition import PCA
import sklearn.neighbors
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance_matrix
from scipy.spatial.distance import squareform, pdist
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    homogeneity_score,
    completeness_score,
)

import ot
import matplotlib.colors as clr
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm

from relspot import RelSpot
from relspot.utils import build_args
from preprocessing import *

# Output and data paths
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
output_dir = PROJECT_ROOT / "results" / "output"
output_dir.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {output_dir}")


DATA_ROOT = Path(os.environ.get("RELSPOT_DATA", PROJECT_ROOT / "data")).expanduser()


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


fix_seed(42)

# Preprocessing and model fitting


def preprocess(
    adata_st_list,
    section_ids=None,
    three_dim_coor=None,
    coor_key="spatial_aligned",
    rad_cutoff=None,
    rad_coef=1.5,
    k_cutoff=12,
    slice_dist_micron=[10, 10, 10],
    c2c_dist=100,
    model="KNN",
):
    assert model in ["Radius", "KNN"]
    adata_st = ad.concat(adata_st_list, label="slice_name", keys=section_ids)
    adata_st.obs["Ground Truth"] = adata_st.obs["Ground Truth"].astype(
        "category")
    adata_st.obs["batch_name"] = adata_st.obs["slice_name"].astype("category")

    print("Start building a graph...")

    if three_dim_coor is None:
        adata_st_ref = adata_st_list[0].copy()
        loc_ref = np.array(adata_st_ref.obsm[coor_key])
        pair_dist_ref = pairwise_distances(loc_ref)
        min_dist_ref = np.sort(np.unique(pair_dist_ref), axis=None)[1]

        if rad_cutoff is None:
            rad_cutoff = min_dist_ref * rad_coef
        print("Radius for graph connection is %.4f." % rad_cutoff)

        if slice_dist_micron is None:
            loc_xy = pd.DataFrame(adata_st.obsm["spatial_aligned"]).values
            loc_z = np.zeros(adata_st.shape[0])
            loc = np.concatenate([loc_xy, loc_z.reshape(-1, 1)], axis=1)
        else:
            if len(slice_dist_micron) != (len(adata_st_list) - 1):
                raise ValueError(
                    "The length of 'slice_dist_micron' should be the number of adatas - 1 !")
            else:
                loc_xy = pd.DataFrame(adata_st.obsm["spatial_aligned"]).values
                loc_z = np.zeros(adata_st.shape[0])
                dim = 0
                for i in range(len(slice_dist_micron)):
                    dim += adata_st_list[i].shape[0]
                    loc_z[dim:] += slice_dist_micron[i] * \
                        (min_dist_ref / c2c_dist)
                loc = np.concatenate([loc_xy, loc_z.reshape(-1, 1)], axis=1)
    else:
        if rad_cutoff is None:
            raise ValueError(
                "Please specify 'rad_cutoff' for finding 3D neighbors!")
        loc = three_dim_coor

    loc = pd.DataFrame(loc)
    loc.index = adata_st.obs.index
    loc.columns = ["x", "y", "z"]

    if model == "Radius":
        nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff).fit(loc)
        distances, indices = nbrs.radius_neighbors(loc, return_distance=True)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(
                pd.DataFrame(zip([it] * indices[it].shape[0],
                                 indices[it], distances[it]))
            )

    if model == "KNN":
        nbrs = sklearn.neighbors.NearestNeighbors(
            n_neighbors=k_cutoff + 1).fit(loc)
        distances, indices = nbrs.kneighbors(loc)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(
                pd.DataFrame(zip([it] * indices.shape[1],
                                 indices[it, :], distances[it, :]))
            )

    KNN_df = pd.concat(KNN_list)
    KNN_df.columns = ["Cell1", "Cell2", "Distance"]

    Spatial_Net = KNN_df.copy()
    Spatial_Net = Spatial_Net.loc[Spatial_Net["Distance"] > 0,]
    id_cell_trans = dict(zip(range(loc.shape[0]), np.array(loc.index)))
    Spatial_Net["Cell1"] = Spatial_Net["Cell1"].map(id_cell_trans)
    Spatial_Net["Cell2"] = Spatial_Net["Cell2"].map(id_cell_trans)

    print("The graph contains %d edges, %d cells." %
          (Spatial_Net.shape[0], adata_st.n_obs))
    print("%.4f neighbors per cell on average." %
          (Spatial_Net.shape[0] / adata_st.n_obs))

    adata_st.uns["Spatial_Net"] = Spatial_Net


    print(f"Shared genes: {adata_st.n_vars}")
    print(f"First 20 shared genes: {list(adata_st.var_names[:20])}")

    return adata_st


def load_adata(section_ids, k_cutoff, rad_cutoff, model, n_top_genes):
    Batch_list = []
    for section_id in section_ids:
        print(section_id)
        input_dir = os.path.join(DATA_ROOT, section_id)
        adata = sc.read_visium(
            path=input_dir,
            count_file=section_id + "_filtered_feature_bc_matrix.h5",
            load_images=True,
        )
        adata.var_names_make_unique(join="++")

        Ann_df = pd.read_csv(
            os.path.join(input_dir, section_id + "_truth.txt"),
            sep="\t", header=None, index_col=0,
        )
        Ann_df.columns = ["Ground Truth"]
        Ann_df[Ann_df.isna()] = "unknown"
        adata.obs["Ground Truth"] = Ann_df.loc[adata.obs_names,
                                               "Ground Truth"].astype("category")

        adata.obs_names = [x + "_" + section_id for x in adata.obs_names]
        adata.var_names_make_unique()
        adata.layers["count"] = adata.X.toarray()


        print(f"Input genes: {adata.n_vars}")
        print(f"First 10 input genes: {list(adata.var_names[:10])}")

        sc.pp.filter_genes(adata, min_cells=50)
        sc.pp.filter_genes(adata, min_counts=10)


        print(f"Genes after quality control: {adata.n_vars}")
        print(f"First 10 filtered genes: {list(adata.var_names[:10])}")

        sc.pp.normalize_total(adata, target_sum=1e6)

        # Select highly variable genes.
        sc.pp.highly_variable_genes(
            adata, flavor="seurat_v3", layer="count", n_top_genes=n_top_genes)

        # Plot gene variability for this section.
        sc.pl.highly_variable_genes(adata, show=False)
        hvg_save_path = output_dir / f'HVG_distribution_{section_id}.png'
        plt.savefig(hvg_save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {hvg_save_path.name}")
        # =================================================================================

        adata = adata[:, adata.var["highly_variable"] == True]
        sc.pp.scale(adata)
        adata = adata[:, adata.var["highly_variable"]]


        print(f"Highly variable genes: {adata.n_vars}")
        print(f"First 10 highly variable genes: {list(adata.var_names[:10])}")

        Batch_list.append(adata)

    Batch_list = align_spots(Batch_list, method="icp", plot=False)

    adata_st = preprocess(
        Batch_list,
        section_ids=section_ids,
        k_cutoff=k_cutoff,
        rad_cutoff=rad_cutoff,
        model=model,
        slice_dist_micron=[10, 10, 10],
    )
    adata_X = PCA(n_components=200, random_state=42).fit_transform(adata_st.X)
    adata_st.obsm["feat"] = adata_X

    return adata_st


def train_one(args, adata, num_clusters):
    net = RelSpot(
        adata,
        tissue_name="Joint sections",
        num_clusters=num_clusters,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_epoch=args.max_epoch,
        gradient_clipping=args.gradient_clipping,
        feat_mask_rate=args.feat_mask_rate,
        edge_drop_rate=args.edge_drop_rate,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        bn=args.bn,
        att_dropout_rate=args.att_dropout_rate,
        fc_dropout_rate=args.fc_dropout_rate,
        use_token=args.use_token,
        rep_loss=args.rep_loss,
        rel_loss=args.rel_loss,
        alpha=args.alpha,
        lam=args.lam,
        random_seed=args.seed,
        nps=args.nps,
    )
    net.train()
    return net.get_adata()


def get_auto_mapping(y_true, y_pred):
    """Match predicted clusters to reference labels with the Hungarian algorithm."""
    valid_mask = (y_true != 'unknown') & (~pd.isna(y_true))
    y_true_clean = y_true[valid_mask].astype(str)
    y_pred_clean = y_pred[valid_mask].astype(str)

    contingency = pd.crosstab(y_true_clean, y_pred_clean)
    row_ind, col_ind = linear_sum_assignment(-contingency.values)

    true_labels = contingency.index.values
    pred_labels = contingency.columns.values

    mapping = {}
    for r, c in zip(row_ind, col_ind):
        mapping[pred_labels[c]] = true_labels[r]

    for p in pred_labels:
        if p not in mapping:
            mapping[p] = f"Unassigned_Cluster_{p}"
    for p in np.unique(y_pred.astype(str)):
        if p not in mapping:
            mapping[p] = f"Unassigned_Cluster_{p}"
    return mapping


# Joint analysis settings
args = build_args()
args.hidden_dim, args.latent_dim = 200, 200
args.max_epoch = 1000
args.lam = 2
args.feat_mask_rate = 0.6
args.edge_drop_rate = 0.2
args.top_genes = 5000
args.rad_cutoff = 200
args.k_cutoff = 21
args.model = "KNN"
slices_list = ["151673", "151674", "151675", "151676"]
num_clusters = 7

# Fit all four sections together.

adata = load_adata(
    slices_list,
    k_cutoff=args.k_cutoff,
    rad_cutoff=args.rad_cutoff,
    model=args.model,
    n_top_genes=args.top_genes,
)

adata = train_one(args, adata, num_clusters)

# Map cluster labels for evaluation.
PD_key = "mclust"
GT_key = "Ground Truth"
LT_key = "eval_pred"
BT_key = "batch_name"


def _normalize_label(label):
    label = str(label).strip()
    if label.upper() == "WM":
        return "WM"
    m = re.match(r'[Ll]ayer[_]?(\d+)', label)
    if m:
        return f"Layer_{m.group(1)}"
    return label


# Standardize layer labels before plotting.
adata.obs[GT_key] = adata.obs[GT_key].astype(
    str).map(_normalize_label).astype("category")

mapping_dict = get_auto_mapping(adata.obs[GT_key], adata.obs[PD_key])
print("Cluster label mapping:", mapping_dict)

adata.obs[PD_key] = adata.obs[PD_key].astype(
    str).map(mapping_dict).astype("category")

adata.obs[PD_key] = adata.obs[PD_key].astype(
    str).map(_normalize_label).astype("category")


# UMAP plots
sc.pp.neighbors(adata, use_rep=LT_key, metric="cosine")
sc.tl.umap(adata)

print("Saving UMAP plots")
umap_color_list = [GT_key, PD_key, BT_key]

for color_key in umap_color_list:
    sc.pl.umap(adata, color=color_key, show=False, size=25)


    safe_name = color_key.replace(" ", "_")
    plt.savefig(
        output_dir / f'UMAP_clusters_{safe_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: UMAP_clusters_{safe_name}.png")


# Evaluate the joint partition by section.
Batch_list = []
for section_id in slices_list:
    Batch_list.append(adata[adata.obs[BT_key] == section_id])

ARI_LIST, ACC_LIST, DIS_LIST, NMI_LIST = [], [], [], []
for idx in range(len(slices_list)):
    ARI, ACC, DIS, NMI = get_metrics(Batch_list[idx], GT_key, PD_key)
    ARI_LIST.append(round(ARI, 3))
    ACC_LIST.append(round(ACC, 3))
    DIS_LIST.append(round(DIS, 4))
    NMI_LIST.append(round(NMI, 4))

# Spatial domain maps
spot_size = 200
title_size = 12

fig, ax = plt.subplots(1, 4, figsize=(10, 5), gridspec_kw={
                       "wspace": 0.05, "hspace": 0.1})
for idx in range(len(slices_list)):
    _sc_ = sc.pl.spatial(
        Batch_list[idx],
        img_key=None,
        color=[PD_key],
        title=[""],
        legend_loc='right margin' if idx == len(slices_list) - 1 else None,
        legend_fontsize=8,
        show=False,
        ax=ax[idx],
        frameon=False,
        spot_size=spot_size,
    )
    _sc_[0].set_title("ARI=" + str(ARI_LIST[idx]), size=title_size)

# Save the combined spatial map.
plt.savefig(
    output_dir / f"figure_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", dpi=150)
plt.savefig(output_dir / 'Spatial_clusters_all.png',
            dpi=300, bbox_inches='tight')
plt.close()
print("Saved: Spatial_clusters_all.png")


print("ARI: ", ARI_LIST)
print("ACC: ", ACC_LIST)
print("DIS: ", DIS_LIST)
print("NMI: ", NMI_LIST)

# ======================== iLISI + domain-preservation LISI + F1LISI + batch ASW ========================
print("Computing integration metrics")


def _get_valid_eval_data(
    adata,
    emb_key,
    batch_key,
    domain_key=None,
    pred_key=None,
    unknown_label="unknown",
):
    """Select valid observations and use predicted domains if annotations are missing."""
    if emb_key not in adata.obsm:
        raise KeyError(f"Embedding {emb_key} is missing from adata.obsm")

    obs = adata.obs.copy()

    if domain_key is not None and domain_key in obs.columns:
        use_domain_key = domain_key
    elif pred_key is not None and pred_key in obs.columns:
        use_domain_key = pred_key
        print(f"Using {pred_key} for domain LISI because {domain_key} is missing.")
    else:
        raise KeyError("Domain LISI requires annotations or predicted labels.")

    valid_mask = (
        obs[batch_key].notna()
        & obs[use_domain_key].notna()
        & (obs[use_domain_key].astype(str).str.lower() != str(unknown_label).lower())
    )

    obs_valid = obs.loc[valid_mask].copy()
    X_valid = adata.obsm[emb_key][valid_mask]

    obs_valid[batch_key] = obs_valid[batch_key].astype(str)
    obs_valid[use_domain_key] = obs_valid[use_domain_key].astype(str)

    return X_valid, obs_valid, use_domain_key


def compute_lisi_metrics(
    X,
    obs,
    batch_key,
    domain_key,
):
    """Compute local mixing, domain preservation and their harmonic mean."""
    lisi_matrix = hm.compute_lisi(X, obs, [batch_key, domain_key])

    ilisi_values = lisi_matrix[:, 0]
    domain_lisi_values = lisi_matrix[:, 1]

    raw_ilisi = float(np.mean(ilisi_values))
    raw_domain_lisi = float(np.mean(domain_lisi_values))

    n_batches = obs[batch_key].nunique()
    n_domains = obs[domain_key].nunique()

    # Scale iLISI from [1, n_batches] to [0, 1].
    if n_batches > 1:
        scaled_ilisi = (raw_ilisi - 1) / (n_batches - 1)
    else:
        scaled_ilisi = 1.0

    # Lower domain LISI indicates better preservation of local domains.

    if n_domains > 1:
        domain_preservation_lisi = (n_domains - raw_domain_lisi) / (n_domains - 1)
    else:
        domain_preservation_lisi = 1.0

    scaled_ilisi = float(np.clip(scaled_ilisi, 0, 1))
    domain_preservation_lisi = float(np.clip(domain_preservation_lisi, 0, 1))

    if scaled_ilisi + domain_preservation_lisi > 0:
        f1lisi = 2 * scaled_ilisi * domain_preservation_lisi / (
            scaled_ilisi + domain_preservation_lisi
        )
    else:
        f1lisi = 0.0

    return {
        "n_batches": n_batches,
        "n_domains": n_domains,
        "ilisi_values": ilisi_values,
        "domain_lisi_values": domain_lisi_values,
        "raw_iLISI": raw_ilisi,
        "scaled_iLISI": scaled_ilisi,
        "raw_domain_LISI": raw_domain_lisi,
        "domain_preservation_LISI": domain_preservation_lisi,
        "F1LISI": float(f1lisi),
    }


def compute_batch_asw(
    X,
    batch_labels,
    metric="cosine",
):
    """Compute batch mixing as one minus the absolute batch silhouette score."""
    batch_labels = np.asarray(batch_labels).astype(str)

    if len(np.unique(batch_labels)) < 2:
        print("Only one batch is present. Batch ASW defaults to 1.0.")
        return {
            "raw_batch_ASW": 0.0,
            "batch_ASW": 1.0,
        }

    raw_asw = float(silhouette_score(X, batch_labels, metric=metric))
    batch_asw = float(1 - abs(raw_asw))
    batch_asw = float(np.clip(batch_asw, 0, 1))

    return {
        "raw_batch_ASW": raw_asw,
        "batch_ASW": batch_asw,
    }


# Prefer reference domains when available.

X_eval, obs_eval, DOMAIN_key_used = _get_valid_eval_data(
    adata=adata,
    emb_key=LT_key,
    batch_key=BT_key,
    domain_key=GT_key,
    pred_key=PD_key,
    unknown_label="unknown",
)

lisi_res = compute_lisi_metrics(
    X=X_eval,
    obs=obs_eval,
    batch_key=BT_key,
    domain_key=DOMAIN_key_used,
)

asw_res = compute_batch_asw(
    X=X_eval,
    batch_labels=obs_eval[BT_key].values,
    metric="cosine",
)

print(f"Embedding: {LT_key}")
print(f"Batch labels: {BT_key}")
print(f"Domain labels: {DOMAIN_key_used}")
print(f"Valid spots: {X_eval.shape[0]}")
print(f"Batch count: {lisi_res['n_batches']}")
print(f"Domain count: {lisi_res['n_domains']}")

print("LISI and ASW results")
print(f"raw iLISI: {lisi_res['raw_iLISI']:.4f}")
print(f"scaled iLISI: {lisi_res['scaled_iLISI']:.4f}")
print(f"raw domain LISI: {lisi_res['raw_domain_LISI']:.4f}")
print(f"domain-preservation LISI: {lisi_res['domain_preservation_LISI']:.4f}")
print(f"F1LISI: {lisi_res['F1LISI']:.4f}")
print(f"raw batch ASW: {asw_res['raw_batch_ASW']:.4f}")
print(f"batch ASW: {asw_res['batch_ASW']:.4f}")

# Export integration metrics.
eval_summary = pd.DataFrame([{
    "method": "RelSpot",
    "embedding": LT_key,
    "batch_key": BT_key,
    "domain_key": DOMAIN_key_used,
    "n_obs": X_eval.shape[0],
    "n_batches": lisi_res["n_batches"],
    "n_domains": lisi_res["n_domains"],
    "raw_iLISI": lisi_res["raw_iLISI"],
    "scaled_iLISI": lisi_res["scaled_iLISI"],
    "raw_domain_LISI": lisi_res["raw_domain_LISI"],
    "domain_preservation_LISI": lisi_res["domain_preservation_LISI"],
    "F1LISI": lisi_res["F1LISI"],
    "raw_batch_ASW": asw_res["raw_batch_ASW"],
    "batch_ASW": asw_res["batch_ASW"],
}])

eval_csv_path = output_dir / "integration_metrics_iLISI_domainLISI_F1LISI_batchASW.csv"
eval_summary.to_csv(eval_csv_path, index=False)
print(f"Saved: {eval_csv_path}")


# LISI distributions
ilisi_array = lisi_res["ilisi_values"]
domain_lisi_array = lisi_res["domain_lisi_values"]

df_lisi_box = pd.concat([
    pd.DataFrame({
        "method": "RelSpot",
        "value": ilisi_array,
        "type": "iLISI",
    }),
    pd.DataFrame({
        "method": "RelSpot",
        "value": domain_lisi_array,
        "type": "domain LISI",
    }),
], axis=0)

plt.figure(figsize=(5, 5))
sns.boxplot(data=df_lisi_box, x="type", y="value", hue="method")
plt.title("LISI Distribution")
plt.tight_layout()

lisi_boxplot_path = output_dir / "LISI_boxplots_iLISI_domainLISI.png"
plt.savefig(lisi_boxplot_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {lisi_boxplot_path}")


# Integration scores
df_score_bar = pd.DataFrame({
    "metric": [
        "scaled iLISI",
        "domain-preservation LISI",
        "F1LISI",
        "batch ASW",
    ],
    "score": [
        lisi_res["scaled_iLISI"],
        lisi_res["domain_preservation_LISI"],
        lisi_res["F1LISI"],
        asw_res["batch_ASW"],
    ],
})

plt.figure(figsize=(6, 4))
sns.barplot(data=df_score_bar, x="metric", y="score")
plt.ylim(0, 1)
plt.xticks(rotation=30, ha="right")
plt.title("Integration Metrics")
plt.tight_layout()

score_barplot_path = output_dir / "Integration_metrics_barplot.png"
plt.savefig(score_barplot_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {score_barplot_path}")

# Spatial gene expression
plt.rcParams['axes.facecolor'] = 'lightgray'
plt.rcParams['figure.facecolor'] = 'lightgray'
gene_list = ['TMSB10']


color_self = clr.LinearSegmentedColormap.from_list(
    'pink_green', ['#450756', '#451464', '#426189', '#2BD32B', '#F9F871'], N=256
)

print("Saving spatial expression plots")
for name in slices_list:
    adata_tmp = adata[adata.obs[BT_key] == name].copy()

    for gene_raw in gene_list:
        # Gene selection can exclude the requested marker.
        if gene_raw in adata_tmp.var_names:
            idx = adata_tmp.var_names.tolist().index(gene_raw)
            val = adata_tmp.X[:, idx]


            if sp.issparse(val):
                val = val.toarray().flatten()
            elif isinstance(val, np.matrix):
                val = np.asarray(val).flatten()

            adata_tmp.obs[f'{gene_raw}(raw)'] = val

            sc_ = sc.pl.spatial(
                adata_tmp,
                img_key=None,
                color=f'{gene_raw}(raw)',
                title=gene_raw,
                color_map=color_self,
                spot_size=200,
                show=False
            )

            save_path = output_dir / f"{gene_raw}_{name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {save_path.name}")
        else:
            print(f"Skipping {gene_raw} in {name}: gene absent after filtering.")

print("All figures saved.")
