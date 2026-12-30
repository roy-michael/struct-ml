"""Implement the seven methods and functions below for Part 2.

Use batched tensor operations. Within a layer you may loop over edge types
(groups), but never over individual nodes or edges. All ID tensors index x
in the current batch. N denotes nodes, B task rows and E edges in a group.
"""

from collections.abc import Iterable

from torch import Tensor, nn


class MessagePassingLayer(nn.Module):
    """Use this same layer class for the FK-MPNN and the meta-path R-GCN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        group_names: Iterable[str],
    ) -> None:
        """Use nn.Linear with bias=False for the node itself and for each group.

        Register all maps so their parameters are trainable.

        Args:
            in_channels: Number of input features per node.
            out_channels: Width of each transformed vector.
            group_names: Ordered group names, either "fk" alone or one per
                meta-path. Keep this order throughout the layer.
        """

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.weight_groups = nn.ModuleDict(
            {name: nn.Linear(in_channels, out_channels, bias=False) for name in
                group_names},
        )

    def forward(self, x: Tensor, edge_groups: dict[str, Tensor]) -> Tensor:
        """Aggregate messages for each receiver and add its own update.

        Args:
            x: Float tensor [N, in_channels] of node representations.
            edge_groups: Group name to long tensor [2, E]. Each column
                contains a sender ID followed by a receiver ID.

        Returns:
            Float tensor [N, out_channels] before activation. For each
            receiver, average transformed messages separately in each group,
            sum these means and add the receiver's transformed vector.
            A group with no messages for that receiver contributes zero.
        """

        agg_total = x.new_zeros((x.size(0), self.out_channels))

        for name, weights in self.weight_groups.items():
            edge_group = edge_groups.get(name)

            # checking for empty groups
            if edge_group is None or edge_group.size(1) == 0:
                continue

            senders, receivers = edge_group

            msgs = self.message(x, senders)
            group_mean = self.aggregate(msgs, receivers, x.size(0))
            agg_total = agg_total + weights(group_mean)

        return self.update(x, agg_total)

    @staticmethod
    def message(x: Tensor, senders: Tensor):
        """Build one message per edge from its sender."""
        return x[senders]  # [E, in_channels]

    @staticmethod
    def aggregate(msgs, receivers, num_nodes):
        """For each receiver, average messages separately in each group"""

        index = receivers.unsqueeze(1).expand_as(msgs)  # [E, in_channels]
        mean_agg = msgs.new_zeros(num_nodes, msgs.size(1))
        mean_agg.scatter_reduce_(
            0,
            index,
            msgs,
            reduce="mean",
            include_self=False,
        )

        return mean_agg  # [N, in_channels]

    def update(self, x: Tensor, agg_messages: Tensor) -> Tensor:
        """Combine each node's self-update with its aggregated neighbor messages."""

        return self.linear(x) + agg_messages  # [N, out_channels]


class PredictionHead(nn.Module):
    """Predict one output per task row from its target representation."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
    ) -> None:
        """Build an MLP with Linear → ReLU → Linear.

        Args:
            in_channels: Width of the target representations.
            hidden_channels: Width of the hidden layer.
            out_channels: One for regression or binary classification,
                otherwise the number of classes.
        """

        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: Tensor, target_ids: Tensor) -> Tensor:
        """Select the target rows and apply the MLP.

        Args:
            x: Float tensor [N, in_channels] of node representations.
            target_ids: Long tensor [B] with one index into x per task row.

        Returns:
            Float tensor [B, out_channels] of raw scores in target_ids
            order, including repeated IDs. Do not apply a final activation.
        """
        x_targets = x[target_ids]
        out = self.layers(x_targets)

        return out


class TuplePredictor(nn.Module):
    """Combine the specified message-passing layers with a prediction head."""

    def __init__(self, layers: list[MessagePassingLayer], head: PredictionHead) -> None:
        """Register the layers and head as trainable submodules.

        Args:
            layers: Message-passing layers in execution order. Empty for the MLP.
            head: Predictor that reads the final node representations.
        """

        super().__init__()

        self.layers = nn.ModuleList(layers)
        self.head = head
        self.relu = nn.ReLU()

    def forward(
        self,
        x: Tensor,
        edge_groups: dict[str, Tensor],
        target_ids: Tensor,
    ) -> Tensor:
        """Apply ReLU after each message-passing layer, then run the head.

        Args:
            x: Frozen Part 1 inputs, a float tensor [N, input_width].
            edge_groups: Group name to long tensor [2, E] of sender and
                receiver IDs. The MLP receives an empty dictionary.
            target_ids: Long tensor [B] indexing the target nodes in x.

        Returns:
            Float tensor [B, out_channels] of raw predictions in task row order.
        """

        h = x
        for layer in self.layers:
            h = layer(h, edge_groups)
            h = self.relu(h)

        out = self.head(h, target_ids)
        return out


def build_model(
    run: str, in_channels: int, hidden_channels: int, out_channels: int,
    metapath_names: dict[str, Tensor],
) -> TuplePredictor:
    """Build one of the three student models. The supplied code builds HAN.

    Args:
        run: "mlp" uses the head alone. "fk_mpnn" uses two independently
            parameterized layers with one group named "fk". "metapath_rgcn"
            uses one layer with one group per meta-path.
        in_channels: Width of the frozen Part 1 inputs.
        hidden_channels: Output width of each message-passing layer and
            hidden width of the prediction head.
        out_channels: Number of raw scores per task row.
        metapath_names: Dictionary mapping meta-path names to edge tensors.
            Use its keys in order to configure the R-GCN.

    Returns:
        A new TuplePredictor whose head takes the final node width as input.
    """

    layers = []
    head_in_channels = hidden_channels

    #  "mlp" uses the head alone.
    if "mlp" == run:
        head_in_channels = in_channels

    #  "fk_mpnn" uses two independently parameterized layers with one group named "fk".
    elif "fk_mpnn" == run:
        layers = [
            MessagePassingLayer(in_channels, hidden_channels, ["fk"]),
            MessagePassingLayer(hidden_channels, hidden_channels, ["fk"]),
        ]

    #  "metapath_rgcn" uses one layer with one group per meta-path.
    elif "metapath_rgcn" == run:
        layers = [
            MessagePassingLayer(in_channels, hidden_channels, metapath_names.keys()),
        ]
    else:
        raise ValueError(f"Unknown run: {run}")

    head = PredictionHead(head_in_channels, hidden_channels, out_channels)

    return TuplePredictor(layers, head)
