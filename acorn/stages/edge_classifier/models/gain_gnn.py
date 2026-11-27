# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter_add
from torch_geometric.utils import softmax

from acorn.utils import make_mlp
from ..edge_classifier_stage import EdgeClassifierStage


class GAIN(EdgeClassifierStage):
    """
    A graph attention interaction network (GAIN), following the InteractionGNN structure.

    The node and edge encoders are the same as in InteractionGNN, and the first round
    aggregates the encoded edges without attention. Every edge network is split into
    attention_heads heads, each an independent MLP (head_hidden wide) producing
    hidden / attention_heads features. In each round, nodes aggregate their incoming and
    outgoing edges weighted by GATv2-style attention:

        alpha_in  = softmax over each target node's incoming edges of a_in . LeakyReLU(e)
        alpha_out = softmax over each source node's outgoing edges of a_out . LeakyReLU(e)
        node input = [x, sum_in(alpha_in * e), sum_out(alpha_out * e)]   (per head)

    Attention only weights the aggregation: the unweighted edges are passed forward to the
    next edge network and the final edge classifier. Like the node and edge networks, all
    message passing rounds share one pair of attention vectors (a_in, a_out).
    """

    def __init__(self, hparams):
        hparams.setdefault("node_net_recurrent", True)
        hparams.setdefault("edge_net_recurrent", True)
        hparams.setdefault("batchnorm", False)
        hparams.setdefault("output_activation", None)
        hparams.setdefault("track_running_stats", False)
        # 2 heads of width 160 keep the total parameters close to InteractionGNN with hidden 256
        hparams.setdefault("attention_heads", 2)
        hparams.setdefault("head_hidden", 160)
        hparams.setdefault("attention_dropout", 0.1)
        hparams.setdefault("attention_negative_slope", 0.2)
        super().__init__(hparams)

        hidden = hparams["hidden"]
        heads = hparams["attention_heads"]
        assert (
            hidden % heads == 0
        ), f"hidden ({hidden}) must be divisible by attention_heads ({heads})"
        self.head_dim = hidden // heads

        if hparams.get("aggregation", "sum") not in ["sum", ["sum"]]:
            warnings.warn(
                "GAIN aggregates attention-weighted edges with a sum; the"
                f" aggregation setting {hparams['aggregation']} is ignored"
            )

        mlp_kwargs = dict(
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=hparams["output_activation"],
            hidden_activation=hparams["hidden_activation"],
            track_running_stats=hparams["track_running_stats"],
        )

        # Setup input network
        self.node_encoder = make_mlp(
            len(hparams["node_features"]),
            [hidden] * hparams["nb_node_layer"],
            **mlp_kwargs,
        )

        # The edge encoder computes initial edge features from connected nodes, as in InteractionGNN
        self.edge_encoder = make_mlp(
            2 * hidden,
            [hidden] * hparams["nb_edge_layer"],
            **mlp_kwargs,
        )

        # The edge network computes new edge features from connected nodes, one MLP per head
        if not hparams["edge_net_recurrent"]:
            self.edge_networks = nn.ModuleList(
                [
                    self.make_edge_heads(3 * hidden, mlp_kwargs)
                    for _ in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.edge_network = self.make_edge_heads(3 * hidden, mlp_kwargs)

        # The node network computes new node features from [x, incoming, outgoing]
        if not hparams["node_net_recurrent"]:
            self.node_networks = nn.ModuleList(
                [
                    make_mlp(
                        3 * hidden,
                        [hidden] * hparams["nb_node_layer"],
                        **mlp_kwargs,
                    )
                    for _ in range(hparams["n_graph_iters"])
                ]
            )
        else:
            self.node_network = make_mlp(
                3 * hidden,
                [hidden] * hparams["nb_node_layer"],
                **mlp_kwargs,
            )

        # One incoming and one outgoing attention vector per head, shared by all rounds
        self.attention_in = self.make_attention_vectors()
        self.attention_out = self.make_attention_vectors()

        # Final edge output classification network
        self.output_edge_classifier = make_mlp(
            3 * hidden,
            [hidden] * hparams["nb_edge_layer"] + [1],
            layer_norm=hparams["layernorm"],
            batch_norm=hparams["batchnorm"],
            output_activation=None,
            hidden_activation=hparams["hidden_activation"],
            track_running_stats=hparams["track_running_stats"],
        )

        self.save_hyperparameters(hparams)

    def make_edge_heads(self, input_size, mlp_kwargs):
        return nn.ModuleList(
            [
                make_mlp(
                    input_size,
                    [self.hparams["head_hidden"]] * (self.hparams["nb_edge_layer"] - 1)
                    + [self.head_dim],
                    **mlp_kwargs,
                )
                for _ in range(self.hparams["attention_heads"])
            ]
        )

    def make_attention_vectors(self):
        # [1, heads, head_dim]; kept in a ParameterList so state dict keys are attention_*.0
        a = nn.Parameter(torch.empty(1, self.hparams["attention_heads"], self.head_dim))
        nn.init.xavier_uniform_(a)
        return nn.ParameterList([a])

    def attend(self, edge_heads, index, num_nodes, a):
        # Attention score: dot with learned vector after LeakyReLU, softmax over the edges sharing index
        scores = (
            F.leaky_relu(edge_heads, self.hparams["attention_negative_slope"]) * a
        ).sum(dim=-1)
        alpha = softmax(scores, index, num_nodes=num_nodes)
        alpha = F.dropout(
            alpha, p=self.hparams["attention_dropout"], training=self.training
        )
        return (edge_heads * alpha.unsqueeze(-1)).flatten(1)

    def edge_step(self, edge_inputs, networks, start, end, num_nodes, i):
        # Each head independently maps the edge inputs to head_dim: [E, heads, head_dim]
        edge_heads = torch.stack([network(edge_inputs) for network in networks], dim=1)

        # i is the message passing round. The final round's edges only feed the classifier,
        # which takes the unweighted edges, so it needs no attention
        if i == self.hparams["n_graph_iters"] - 1:
            return edge_heads.flatten(1), None, None
        e_in = self.attend(edge_heads, end, num_nodes, self.attention_in[0])
        e_out = self.attend(edge_heads, start, num_nodes, self.attention_out[0])
        # Flattened after the attention so autograd accumulates the gradients of edge_heads
        # in the same order as the original implementation (bitwise-identical training)
        return edge_heads.flatten(1), e_in, e_out

    def message_step(self, x, start, end, e, e_in, e_out, i):
        # Compute new node features from the attention-weighted edges
        node_inputs = torch.cat(
            [
                x,
                scatter_add(e_in, end, dim=0, dim_size=x.shape[0]),
                scatter_add(e_out, start, dim=0, dim_size=x.shape[0]),
            ],
            dim=-1,
        )

        if not self.hparams["node_net_recurrent"]:
            x_out = self.node_networks[i](node_inputs)
        else:
            x_out = self.node_network(node_inputs)

        # Compute new edge features and this round's attention-weighted edges
        edge_inputs = torch.cat([x_out[start], x_out[end], e], dim=-1)
        if not self.hparams["edge_net_recurrent"]:
            networks = self.edge_networks[i]
        else:
            networks = self.edge_network
        e, e_in, e_out = self.edge_step(
            edge_inputs, networks, start, end, x.shape[0], i
        )

        return x_out, e, e_in, e_out

    def output_step(self, x, start, end, e):
        classifier_inputs = torch.cat([x[start], x[end], e], dim=1)
        scores = self.output_edge_classifier(classifier_inputs).squeeze(-1)

        if (
            self.hparams.get("undirected")
            and self.hparams.get("dataset_class") != "HeteroGraphDataset"
        ):
            scores = torch.mean(scores.view(2, -1), dim=0)

        return scores

    def forward(self, batch, **kwargs):
        x = torch.stack(
            [batch[feature] for feature in self.hparams["node_features"]], dim=-1
        ).float()
        start, end = batch.edge_index
        if "undirected" in self.hparams and self.hparams["undirected"]:
            start, end = torch.cat([start, end]), torch.cat([end, start])

        # Encode the graph features into the hidden space
        x.requires_grad = True
        x = checkpoint(self.node_encoder, x, use_reentrant=False)
        e = checkpoint(
            self.edge_encoder, torch.cat([x[start], x[end]], dim=1), use_reentrant=False
        )

        # The first round aggregates the encoded edges without attention, as in InteractionGNN
        e_in, e_out = e, e

        # Loop over iterations of edge and node networks
        for i in range(self.hparams["n_graph_iters"]):
            x, e, e_in, e_out = checkpoint(
                self.message_step, x, start, end, e, e_in, e_out, i, use_reentrant=False
            )

        return self.output_step(x, start, end, e)
