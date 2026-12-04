import torch
import torch.nn as nn
from .pos_enc import PEG
from .utils import get_activation
from .conv import GATv2Conv
import torch.nn.functional as F


class Model(torch.nn.Module):
    def __init__(self, encoder, out_dim, args=None):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(args.embed_dim, out_dim)

    def forward(
        self, x, edge_index, eigvals=None, eigvecs=None, mask_tokens=None, PE=None
    ):
        h, pe = self.encoder.embed(x, edge_index, eigvals, eigvecs, mask_tokens, PE)
        pred = self.classifier(h)
        return pred, pe


class GraphEncoder(torch.nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.gnn_dropout = 0
        self.num_layer = 3
        emb_dim = 200
        heads = 2
        hid_dim = emb_dim // heads
        gnn_activation = "elu"


        self.gnns = nn.ModuleList()
        if self.num_layer == 1:
            self.gnns.append(
                GATv2Conv(in_channels=emb_dim, out_channels=hid_dim, heads=heads)
            )
        else:
            self.gnns.append(
                GATv2Conv(in_channels=emb_dim, out_channels=hid_dim, heads=heads)
            )
            self.activations = nn.ModuleList()
            for layer in range(self.num_layer - 1):
                self.gnns.append(
                    GATv2Conv(in_channels=emb_dim, out_channels=hid_dim, heads=heads)
                )
                self.activations.append(get_activation(gnn_activation))


        self.pe_enc = PEG()


    def forward(self, x, x_masked, edge_index, PE=None, PE_noise=None):
        pe = None
        pe = self.pe_enc(PE)  # [e_sum, 1] -> [e_sum, head]
        pe_noise = self.pe_enc(PE_noise)

        h_list = [x]
        h_masked_list = [x_masked]
        pe_list = [pe]
        pe_noise_list = [pe_noise]
        for layer in range(self.num_layer):
            h = F.dropout(h_list[layer], p=self.gnn_dropout,
                          training=self.training)
            h, pe_noise = self.gnns[layer](h, pe_noise_list[layer], edge_index)

            h_masked = F.dropout(
                h_masked_list[layer], p=self.gnn_dropout, training=self.training)
            h_masked, pe = self.gnns[layer](
                h_masked, pe_list[layer], edge_index)

            if layer != self.num_layer - 1:
                h = self.activations[layer](h)
                h_masked = self.activations[layer](h_masked)

            h_masked_list.append(h_masked)
            h_list.append(h)
            pe_noise_list.append(pe_noise)
            pe_list.append(pe)

        return h_masked_list[-1], pe_noise_list[-1]

    def embed(self, x, edge_index, PE=None):
        pe = self.pe_enc(PE)

        h_list = [x]
        pe_list = [pe]
        for layer in range(self.num_layer):
            h = F.dropout(h_list[layer], p=self.gnn_dropout, training=self.training)
            h, pe = self.gnns[layer](h, pe_list[layer], edge_index)

            if layer != self.num_layer - 1:
                h = self.activations[layer](h)

            h_list.append(h)
            pe_list.append(pe)

        return h_list[-1], pe_list[-1]
