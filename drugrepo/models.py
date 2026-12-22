"""The two neural networks. Both score a batch of drugs against every disease at once."""

import torch
from torch import Tensor, nn


class Encoder(nn.Module):
    """Project one feature vector to the shared dimension."""

    def __init__(self, in_dim: int, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU())

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TwoTower(nn.Module):
    """One vector per drug, one per disease; the score is their dot product.

    use_drug_id adds a learned vector per drug. It is only useful when test drugs also
    appear in training. Diseases always do, so they always get one.
    """

    def __init__(
        self, view_dims: dict[str, int], disease_dim: int, n_drugs: int, n_diseases: int,
        dim: int = 256, dropout: float = 0.3, use_drug_id: bool = False,
    ):
        super().__init__()
        self.views = list(view_dims)
        self.view_encoders = nn.ModuleDict({v: Encoder(d, dim, dropout) for v, d in view_dims.items()})
        self.drug_id = nn.Embedding(n_drugs, dim) if use_drug_id else None
        self.disease_encoder = Encoder(disease_dim, dim, dropout)
        self.disease_id = nn.Embedding(n_diseases, dim)
        self.disease_bias = nn.Parameter(torch.zeros(n_diseases))
        for embedding in [self.drug_id, self.disease_id]:
            if embedding is not None:
                nn.init.normal_(embedding.weight, std=0.02)

        n_tokens = len(self.views) + use_drug_id
        self.drug_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim * n_tokens, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, dim),
        )
        self.disease_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim))
        self.drug_bias = nn.Linear(dim, 1)

    def encode_views(self, views: dict[str, Tensor]) -> Tensor:
        """(drugs, views, dim): one vector per view of each drug."""
        return torch.stack([self.view_encoders[v](views[v]) for v in self.views], dim=1)

    def match(self, encoded: Tensor, index: Tensor, disease_features: Tensor) -> Tensor:
        tokens = encoded.flatten(1)
        if self.drug_id is not None:
            tokens = torch.cat([tokens, self.drug_id(index)], dim=1)
        drug = self.drug_head(tokens)
        disease = self.disease_head(self.disease_encoder(disease_features) + self.disease_id.weight)
        return drug @ disease.T / drug.shape[1] ** 0.5 + self.disease_bias + self.drug_bias(drug)

    def forward(self, index: Tensor, views: dict[str, Tensor], disease_features: Tensor, memory: "Memory") -> Tensor:
        return self.match(self.encode_views({v: x[index] for v, x in views.items()}), index, disease_features)


class Memory:
    """The training drugs and their known diseases, which NeighbourAttention can look up."""

    def __init__(self, drugs: Tensor, labels: Tensor, groups: Tensor):
        self.drugs = drugs  # indices of the training drugs
        self.labels = labels[drugs]
        self.prevalence = (self.labels.sum(0) + 0.5) / (len(drugs) + 1)
        self.groups = groups


class NeighbourAttention(TwoTower):
    """TwoTower plus attention over the training drugs.

    A drug (query) attends to the training drugs (keys) and reads which diseases they are
    linked to (values). There is one attention head per view, so "similar" is learned
    separately for structure, targets, text, and so on. The attention weights say which
    known drugs a prediction comes from.

    A drug never attends to itself or to a variant of itself. Otherwise it could read its
    own answers during training, which it cannot do for a new drug.
    """

    def __init__(self, *args, dim: int = 256, dropout: float = 0.3, **kwargs):
        super().__init__(*args, dim=dim, dropout=dropout, **kwargs)
        n_views = len(self.views)
        self.query = nn.Parameter(torch.eye(dim).repeat(n_views, 1, 1))
        self.log_temperature = nn.Parameter(torch.full((n_views,), 2.3))
        self.head_weight = nn.Parameter(torch.full((n_views,), 0.5 / n_views))
        self.log_smoothing = nn.Parameter(torch.tensor(-2.3))

    def attention(self, encoded: Tensor, index: Tensor, views: dict[str, Tensor], memory: Memory) -> Tensor:
        """(batch, views, training drugs): each row of weights sums to 1."""
        keys = self.encode_views({v: x[memory.drugs] for v, x in views.items()})
        query = nn.functional.normalize(torch.einsum("bvc,vcd->bvd", encoded, self.query), dim=-1)
        similarity = torch.einsum("bvd,mvd->bvm", query, nn.functional.normalize(keys, dim=-1))
        similarity = similarity * self.log_temperature.exp()[:, None]
        same_molecule = memory.groups[index][:, None] == memory.groups[memory.drugs][None]
        return similarity.masked_fill(same_molecule[:, None], float("-inf")).softmax(-1)

    def forward(self, index: Tensor, views: dict[str, Tensor], disease_features: Tensor, memory: Memory) -> Tensor:
        encoded = self.encode_views({v: x[index] for v, x in views.items()})
        votes = self.attention(encoded, index, views, memory) @ memory.labels
        # How much more frequent is the disease among the neighbours than overall?
        smoothing = self.log_smoothing.exp()
        lift = torch.log((votes + smoothing * memory.prevalence) / ((1 + smoothing) * memory.prevalence))
        return self.match(encoded, index, disease_features) + torch.einsum("bvd,v->bd", lift, self.head_weight)


MODELS = {"two_tower": TwoTower, "neighbour_attention": NeighbourAttention}
