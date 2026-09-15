"""GraphSAGE model implementations for heterogeneous graphs."""

import logging

import dgl
import torch.nn.functional as F
from dgl.nn import HeteroEmbedding, HeteroLinear, SAGEConv
from torch import nn

from spatiGNN.config.config import DROPOUT_RATE_1, DROPOUT_RATE_2

# --- Logging Setup ---
logger = logging.getLogger(__name__)
# --- End Logging Setup ---


class GraphSAGE(nn.Module):
    """GraphSAGE model for cell-gene interaction prediction."""

    def __init__(self, in_feats: int, h_feats: int):
        """Initialize the GraphSAGE model.

        Args:
            in_feats: Input feature dimension
            h_feats: Hidden feature dimension

        """
        super(GraphSAGE, self).__init__()
        self.current_layer = 0

        # First layer convolutions
        self.conv1 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                ),
            },
            aggregate="sum",
        )

        # Second layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
            },
            aggregate="sum",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
            },
            aggregate="sum",
        )

        # Linear layer
        self.Lin1 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)

        # Fourth layer convolutions
        self.conv4 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                ),
            },
            aggregate="sum",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
            },
            aggregate="sum",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
            },
            aggregate="sum",
        )

        # Second linear layer
        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)

        # Gene embedding layer
        self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)

    def forward(self, g: dgl.DGLHeteroGraph, in_feat: dict) -> dict:
        """Forward pass of the model.

        Args:
            g: Heterogeneous graph
            in_feat: Input features for each node type

        Returns:
            Node embeddings for each node type

        """
        self.current_layer = 0

        # ******** WORK ON A COPY OF in_feat ********
        h_dict = {k: v for k, v in in_feat.items()}  # Shallow copy

        # Embed gene features using the copy
        # Ensure indices are long before embedding
        gene_indices = h_dict["gene"].long()
        embedded_genes = self.embed({"gene": gene_indices})["gene"]
        h_dict["gene"] = embedded_genes  # Update the copy with embeddings
        # ******** END COPY MODIFICATION ********

        # First set of convolutions (use h_dict instead of in_feat)
        h = self.conv1(
            g,
            h_dict,  # Use the modified copy
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: F.relu(v) for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h = self.Lin1(h)

        # Second set of convolutions
        h1 = self.conv4(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h = self.Lin2(h)

        if logger.isEnabledFor(logging.DEBUG):
            for name, h_tensor in h.items():
                stride0 = (
                    h_tensor.stride(0)
                    if hasattr(h_tensor, "stride") and len(h_tensor.shape) > 0
                    else "N/A"
                )
                logging.debug(
                    "Layer Output (Final)  ntype=%s  out=%s  stride0=%s",
                    name,
                    tuple(h_tensor.shape),
                    stride0,
                )

        return h


class GraphSAGE_gc(GraphSAGE):
    """GraphSAGE model with gene-gene interactions."""

    def __init__(self, in_feats: int, h_feats: int):
        """Initialize the GraphSAGE model with gene-gene interactions.

        Args:
            in_feats: Input feature dimension
            h_feats: Hidden feature dimension

        """
        super(GraphSAGE_gc, self).__init__(in_feats, h_feats)

        # Update convolutions to include gene-gene interactions
        self.conv1 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                ),
                "gene2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                ),
            },
            aggregate="sum",
        )

        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
            },
            aggregate="sum",
        )

        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool"),
            },
            aggregate="sum",
        )

        self.Lin1 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)

        self.conv4 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                ),
            },
            aggregate="sum",
        )

        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
            },
            aggregate="sum",
        )

        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool"),
            },
            aggregate="sum",
        )

        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)

        self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)

    def forward(self, g: dgl.DGLHeteroGraph, in_feat: dict) -> dict:
        """Forward pass of the model with gene-gene interactions.

        Args:
            g: Heterogeneous graph
            in_feat: Input features for each node type

        Returns:
            Node embeddings for each node type

        """
        # ******** WORK ON A COPY OF in_feat ********
        h_dict = {k: v for k, v in in_feat.items()}  # Shallow copy

        # Embed gene features using the copy
        # Ensure indices are long before embedding
        gene_indices = h_dict["gene"].long()
        embedded_genes = self.embed({"gene": gene_indices})["gene"]
        h_dict["gene"] = embedded_genes  # Update the copy with embeddings
        # ******** END COPY MODIFICATION ********

        # First set of convolutions (use h_dict instead of in_feat)
        h = self.conv1(
            g,
            h_dict,  # Use the modified copy
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: F.relu(v) for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h = self.Lin1(h)

        # Second set of convolutions
        h1 = self.conv4(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + F.relu(v) for k, v in h1.items()}

        h = self.Lin2(h)

        return h
