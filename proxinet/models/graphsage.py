"""GraphSAGE model implementations for heterogeneous graphs."""

import logging

import dgl
import torch
import torch.nn.functional as F
from dgl.nn import HeteroEmbedding, HeteroLinear, SAGEConv
from torch import nn

from spatiGNN.config.config import DROPOUT_RATE_1, DROPOUT_RATE_2, DEVICE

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
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,  
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                # "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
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
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                # "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second linear layer
        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Seventh layer convolutions
        self.conv7 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,  
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Eighth layer convolutions
        self.conv8 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Ninth layer convolutions
        self.conv9 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Linear layer
        self.Lin3 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Gene embedding layer
        # self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)
        self.embed = nn.Embedding(in_feats, in_feats, max_norm=100)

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
        # embedded_genes = self.embed({"gene": gene_indices})["gene"]
        embedded_genes = self.embed(gene_indices)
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
        # h = {k: F.relu(v) for k, v in h.items()}
        h = {k: v for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin1(h)

        # Second set of convolutions

        h1 = self.conv4(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin2(h)
        
        # Third set of convolutions
        h1 = self.conv7(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv8(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv9(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin3(h)
        
        # h = {k: F.sigmoid(v) for k, v in h.items()}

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
    
    
class GraphSAGE_old(nn.Module):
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
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,  
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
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
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second linear layer
        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Gene embedding layer
        # self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)
        self.embed = nn.Embedding(in_feats, in_feats, max_norm=100)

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
        # embedded_genes = self.embed({"gene": gene_indices})["gene"]
        embedded_genes = self.embed(gene_indices)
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
        # h = {k: F.relu(v) for k, v in h.items()}
        h = {k: v for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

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
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h = self.Lin2(h)
        
        # h = {k: F.sigmoid(v) for k, v in h.items()}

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
        self.conv01 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(in_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(in_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(in_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )
        
        # First layer convolutions
        self.conv1 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                # "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Linear layer
        self.Lin1 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        self.conv02 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Fourth layer convolutions
        self.conv4 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                # "cell2gene": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
                # "gene2cell": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
                # "gene2gene": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                # "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                # "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second linear layer
        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        self.conv03 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )
        
        # Seventh layer convolutions
        self.conv7 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Eighth layer convolutions
        self.conv8 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Ninth layer convolutions
        self.conv9 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Third linear layer
        self.Lin3 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Tenth layer convolutions
        self.conv10 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Eleventh layer convolutions
        self.conv11 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Twelth layer convolutions
        self.conv12 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )
        
        # Fourth linear layer
        self.Lin4 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Thirteenth layer convolutions
        self.conv13 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Fourteeth layer convolutions
        self.conv14 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Fifteenth layer convolutions
        self.conv15 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )
        
        # Fifth linear layer
        self.Lin5= HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)

        # Gene embedding layer
        # self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)
        self.embed = nn.Embedding(in_feats, in_feats, max_norm=100)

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
        # embedded_genes = self.embed({"gene": gene_indices})["gene"]
        embedded_genes = self.embed(gene_indices)
        h_dict["gene"] = embedded_genes  # Update the copy with embeddings
        # cell_indices = h_dict["cell"].long()
        # embedded_cells = self.embed({"cell": cell_indices})["cell"]
        # h_dict["cell"] = embedded_cells  # Update the copy with embeddings
        # ******** END COPY MODIFICATION ********
        
        # h = self.conv01(
            # g,
            # h_dict,  # Use the modified copy
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: v for k, v in h.items()}
        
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
        # h = {k: F.relu(v) for k, v in h.items()}
        h = {k: v for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin1(h)
        
        # h = self.conv02(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: v for k, v in h.items()}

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
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin2(h)
        
        # h = self.conv03(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: v for k, v in h.items()}
        
        # Third set of convolutions
        h1 = self.conv7(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv8(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv9(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        # h = self.Lin3(h)
        
        # Fourth set of convolutions
        # h1 = self.conv10(
            # g,
            # h1,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: h[k] + v for k, v in h1.items()}

        # h1 = self.conv11(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: h[k] + v for k, v in h1.items()}

        # h1 = self.conv12(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: h[k] + v for k, v in h1.items()}
        
        # h = self.Lin4(h)
        
        # Fifth set of convolutions
        # h1 = self.conv13(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
        # )
        # h = {k: h[k] + v for k, v in h1.items()}

        # h1 = self.conv14(
            # g,
            #h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                # "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
             # },
        # )
        # h = {k: h[k] + v for k, v in h1.items()}

        # h1 = self.conv15(
            # g,
            # h,
            # mod_kwargs={
                # "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                # "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                 #"gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            # },
         #)
        # h = {k: h[k] + v for k, v in h1.items()}
        
        # h = self.Lin5(h)
        
        # h = {k: F.sigmoid(v) for k, v in h.items()}

        return h

    
class GraphSAGE_gc_old(GraphSAGE):
    """GraphSAGE model with gene-gene interactions."""

    def __init__(self, in_feats: int, h_feats: int):
        """Initialize the GraphSAGE model with gene-gene interactions.

        Args:
            in_feats: Input feature dimension
            h_feats: Hidden feature dimension

        """
        super(GraphSAGE_gc, self).__init__(in_feats, h_feats)

        # Update convolutions to include gene-gene interactions
        # First layer convolutions
        self.conv1 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "pool"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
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
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                # "cell2gene": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
                # "gene2cell": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
                # "gene2gene": SAGEConv(
                    # h_feats,
                    # h_feats,
                    # "lstm",
                    # feat_drop=DROPOUT_RATE_2,
                # ),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "gcn"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "gcn"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                # "cell2gene": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2cell": SAGEConv(h_feats, h_feats, "pool"),
                # "gene2gene": SAGEConv(h_feats, h_feats, "pool"),
                "cell2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "mean", norm=F.normalize, activation=F.relu),
            },
            # aggregate="sum",
            aggregate="mean",
        )

        # Second linear layer
        self.Lin2 = HeteroLinear({"cell": h_feats, "gene": h_feats}, h_feats)
        
        # Gene embedding layer
        # self.embed = HeteroEmbedding({"gene": in_feats}, in_feats)
        self.embed = nn.Embedding(in_feats, in_feats, max_norm=100)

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
        # embedded_genes = self.embed({"gene": gene_indices})["gene"]
        embedded_genes = self.embed(gene_indices)
        h_dict["gene"] = embedded_genes  # Update the copy with embeddings
        # cell_indices = h_dict["cell"].long()
        # embedded_cells = self.embed({"cell": cell_indices})["cell"]
        # h_dict["cell"] = embedded_cells  # Update the copy with embeddings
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
        # h = {k: F.relu(v) for k, v in h.items()}
        h = {k: v for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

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
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        # h = {k: h[k] + F.relu(v) for k, v in h1.items()}
        h = {k: h[k] + v for k, v in h1.items()}

        h = self.Lin2(h)
        
        # h = {k: F.sigmoid(v) for k, v in h.items()}

        return h

    
class GraphSAGE_imp(GraphSAGE):
    """GraphSAGE model with gene-gene interactions."""

    def __init__(self, in_feats: int, h_feats: int):
        """Initialize the GraphSAGE model with gene-gene interactions.

        Args:
            in_feats: Input feature dimension
            h_feats: Hidden feature dimension

        """
        super(GraphSAGE_imp, self).__init__(in_feats, h_feats)

        # Update convolutions to include gene-gene interactions
        # First layer convolutions
        self.conv1 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    in_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_1,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv2 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Third layer convolutions
        self.conv3 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Fourth layer convolutions
        self.conv4 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Fifth layer convolutions
        self.conv5 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Sixth layer convolutions
        self.conv6 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )
        
        # Seventh layer convolutions
        self.conv7 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2cell": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
                "gene2gene": SAGEConv(
                    h_feats,
                    h_feats,
                    "mean",
                    feat_drop=DROPOUT_RATE_2,
                    norm=F.normalize,
                    activation=F.relu,
                ),
            },
            aggregate="mean",
        )

        # Eighth layer convolutions
        self.conv8 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Ninth layer convolutions
        self.conv9 = dgl.nn.HeteroGraphConv(
            {
                "cell2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2cell": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
                "gene2gene": SAGEConv(h_feats, h_feats, "pool", norm=F.normalize, activation=F.relu),
            },
            aggregate="mean",
        )

        # Gene embedding layer
        self.embed = nn.Embedding(in_feats, in_feats, max_norm=100)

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
        embedded_genes = self.embed(gene_indices)
        h_dict["gene"] = embedded_genes  # Update the copy with embeddings
        # ******** END COPY MODIFICATION ********
        
        m_c2g = (g.edges["cell2gene"].data["w"] == -1.0)
        m_g2c = (g.edges["gene2cell"].data["w"] == -1.0)
        g.edges["cell2gene"].data["w"][m_c2g] = nn.Parameter(torch.ones(m_c2g.sum()).to(DEVICE))
        g.edges["gene2cell"].data["w"][m_g2c] = nn.Parameter(torch.ones(m_g2c.sum()).to(DEVICE))
        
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
        h = {k: v for k, v in h.items()}

        h1 = self.conv2(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv3(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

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
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv5(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv6(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}
        
        # Third set of convolutions
        h1 = self.conv7(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv8(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        h1 = self.conv9(
            g,
            h,
            mod_kwargs={
                "cell2gene": {"edge_weight": g.edges["cell2gene"].data["w"]},
                "gene2cell": {"edge_weight": g.edges["gene2cell"].data["w"]},
                "gene2gene": {"edge_weight": g.edges["gene2gene"].data["w"]},
            },
        )
        h = {k: h[k] + v for k, v in h1.items()}

        return h
