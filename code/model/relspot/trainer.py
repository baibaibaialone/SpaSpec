import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.utils import to_scipy_sparse_matrix, to_undirected, degree
from torch_geometric.utils import get_laplacian
from .preprocess import load_feat, Cal_Spatial_Net, Transfer_pytorch_Data
from .utils import fix_seed, Stats_Spatial_Net, mclust_R
from .model import RelSpotAutoencoder
from torch_geometric.utils import (
    add_self_loops,
    remove_self_loops,
)
from .encoder import *


class RelSpot:
    def __init__(
        self,
        adata,
        tissue_name="Joint sections",
        num_clusters=20,
        top_genes=4000,
        genes_model="hvg",  # 'pca', 'hvg'
        rad_cutoff=300,
        k_cutoff=12,
        graph_model="Radius",  # 'Radius', 'KNN'
        device=torch.device("cuda:1"),
        learning_rate=0.01,
        weight_decay=0,
        max_epoch=1500,
        gradient_clipping=5,
        feat_mask_rate=0.3,
        edge_drop_rate=0.6,
        hidden_dim=512,
        latent_dim=256,
        bn=True,
        att_dropout_rate=0.2,
        fc_dropout_rate=0.5,
        use_token=True,
        alpha=2,
        rep_loss="cse",
        rel_loss="ce",
        lam=1.4,
        random_seed=2024,
        nps=30,
    ):

        self.__adata = adata.copy()
        self.__tissue_name = tissue_name
        self.__top_genes = top_genes
        self.__genes_model = genes_model
        self.__rad_cutoff = rad_cutoff
        self.__k_cutoff = k_cutoff
        self.__graph_model = graph_model
        self.__device = device
        self.__learning_rate = learning_rate
        self.__weight_decay = weight_decay
        self.__max_epoch = max_epoch
        self.__gradient_clipping = gradient_clipping
        self.__feat_mask_rate = feat_mask_rate
        self.__edge_drop_rate = edge_drop_rate
        self.__hidden_dim = hidden_dim
        self.__latent_dim = latent_dim
        self.__bn = bn
        self.__att_dropout_rate = att_dropout_rate
        self.__fc_dropout_rate = fc_dropout_rate
        self.__use_token = use_token
        self.__alpha = alpha
        self.__rep_loss = rep_loss
        self.__rel_loss = rel_loss
        self.__lam = lam
        self.__nps = nps
        self.__random_seed = random_seed

        fix_seed(random_seed)

        if (
            "highly_variable" not in self.__adata.var.keys()
            and "feat" not in adata.obsm.keys()
        ):
            self.__adata = load_feat(
                self.__adata, top_genes=self.__top_genes, model=self.__genes_model
            )

        if "Spatial_Net" not in self.__adata.uns.keys():
            Cal_Spatial_Net(
                self.__adata,
                rad_cutoff=self.__rad_cutoff,
                k_cutoff=self.__k_cutoff,
                model=self.__graph_model,
            )

        self.num_clusters = num_clusters
        print(self.__adata.obsm["feat"].shape)

    def train(self):
        data = Transfer_pytorch_Data(self.__adata).to(self.__device)
        index, attr = get_laplacian(data.edge_index, normalization="sym")
        L = to_scipy_sparse_matrix(index, attr)



        L = torch.FloatTensor(L.todense())
        print("Laplacian shape:", L.shape)
        print("Laplacian contains NaN:", torch.isnan(L).any().item())
        print("Laplacian contains Inf:", torch.isinf(L).any().item())
        e, u = torch.linalg.eigh(L)

        # e, u = scipy.sparse.linalg.eigsh(L, k=800, which='SA', tol=1e-5)

        data.e = torch.FloatTensor(e)
        data.u = torch.FloatTensor(u)
        x = data.x
        max_freqs = 300
        edge = data.edge_index.long().to(self.__device)
        e = data.e[:max_freqs].float().to(self.__device)
        u = data.u[:, :max_freqs].float().to(self.__device)
        edge_index_pe, _ = remove_self_loops(edge, None)
        edge_index_pe, _ = add_self_loops(
            edge_index_pe, fill_value="mean", num_nodes=u.shape[0]
        )
        PE = torch.linalg.norm(
            u[edge_index_pe[0]] - u[edge_index_pe[1]], dim=-1
        )  # [e_sum, 1]

        output_dim = input_dim = data.x.shape[-1]
        features_dims = [input_dim, self.__hidden_dim,
                         self.__latent_dim, output_dim]

        encoder = GraphEncoder(out_dim=output_dim).to(self.__device)

        self.model = RelSpotAutoencoder(
            encoder,
            features_dims,
            bn=self.__bn,
            att_dropout_rate=self.__att_dropout_rate,
            fc_dropout_rate=self.__fc_dropout_rate,
            use_token=self.__use_token,
            alpha=self.__alpha,
            edge_drop_rate=self.__edge_drop_rate,
            feat_mask_rate=self.__feat_mask_rate,
            rep_loss=self.__rep_loss,
            rel_loss=self.__rel_loss,
        ).to(self.__device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            self.__learning_rate,
            weight_decay=self.__weight_decay,
        )

        epoch_iter = tqdm(range(self.__max_epoch))
        for epoch in epoch_iter:
            self.model.train()
            encoder.train()

            self.optimizer.zero_grad()
            loss = self.model(data, u=u, PE=PE,
                              edge_index_pe=edge_index_pe)

            loss.backward()
            gradient_clipping = self.__gradient_clipping
            if gradient_clipping > 1:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), gradient_clipping
                )
            self.optimizer.step()
            epoch_iter.set_description(
                f"{self.__tissue_name} | Epoch {epoch + 1} | Training loss {loss.item():.4f}"
            )
        with torch.no_grad():
            self.model.eval()
            encoder.eval()
            h = self.model.embed(data=data, PE=PE)

            rep = h.to("cpu").detach().numpy()

            if rep.shape[-1] > 64:
                from sklearn.decomposition import PCA

                pca = PCA(n_components=self.__nps)
                rep = pca.fit_transform(rep)
            self.__adata.obsm["eval_pred"] = rep

            mclust_R(
                self.__adata,
                num_cluster=self.num_clusters,
                used_obsm="eval_pred",
                key_added_pred="mclust",
                random_seed=self.__random_seed,
            )

    def show_Stats_Spatial_Net(self):
        Stats_Spatial_Net(self.__adata)

    def get_adata(self):
        return self.__adata
