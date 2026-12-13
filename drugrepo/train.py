"""Train one network on one split and return its scores for every (drug, disease) pair."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from drugrepo.data import Dataset
from drugrepo.models import MODELS, Memory, TwoTower
from drugrepo.splits import Split


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Same value as scikit-learn's (up to ties), but fast enough to run every epoch."""
    ranked = labels[scores.argsort(descending=True)].double()
    precision = ranked.cumsum(0) / torch.arange(1, len(ranked) + 1, device=ranked.device)
    return float((precision * ranked).sum() / ranked.sum())


@dataclass
class Config:
    """One setting for every experiment, chosen on the validation parts of three folds."""

    model: str = "neighbour_attention"
    dim: int = 256
    dropout: float = 0.3
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    batch_drugs: int = 64
    max_epochs: int = 200
    patience: int = 15
    seed: int = 0


class Trainer:
    def __init__(self, data: Dataset, views: list[str], use_drug_id: bool, config: Config):
        torch.manual_seed(config.seed)
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        self.views = {v: tensor(data.drug_views[v]) for v in views}
        self.disease_features = tensor(data.disease_features)
        self.groups = torch.as_tensor(data.drug_groups, device=self.device)
        self.memory: Memory | None = None  # set by fit()
        self.model: TwoTower = MODELS[config.model](
            {v: x.shape[1] for v, x in self.views.items()},
            self.disease_features.shape[1], len(data.drugs), len(data.diseases),
            dim=config.dim, dropout=config.dropout, use_drug_id=use_drug_id,
        ).to(self.device)

    def _forward(self, index: torch.Tensor) -> torch.Tensor:
        return self.model(index, self.views, self.disease_features, self.memory)

    @torch.no_grad()
    def _predict(self) -> torch.Tensor:
        self.model.eval()
        batches = torch.arange(len(self.groups), device=self.device).split(self.config.batch_drugs)
        return torch.cat([self._forward(b) for b in batches]).float()

    def predict(self) -> np.ndarray:
        return self._predict().cpu().numpy()

    @torch.no_grad()
    def neighbours(self, drug: int) -> tuple[np.ndarray, np.ndarray]:
        """Training drug indices, and the (views, training drugs) attention they receive."""
        self.model.eval()
        index = torch.tensor([drug], device=self.device)
        encoded = self.model.encode_views({v: x[index] for v, x in self.views.items()})
        weights = self.model.attention(encoded, index, self.views, self.memory)[0]
        return self.memory.drugs.cpu().numpy(), weights.float().cpu().numpy()

    def fit(self, split: Split, val_labels: np.ndarray) -> dict:
        """Every cell of the training drugs is used: no negative sampling.

        Stops when validation AUPRC stops improving and restores the best weights.
        """
        labels = torch.as_tensor(split.train_labels, device=self.device)
        train_drugs = torch.as_tensor(np.flatnonzero(split.train_mask.any(1)), device=self.device)
        self.memory = Memory(train_drugs, labels, self.groups)
        with torch.no_grad():  # start from each disease's frequency in the training data
            self.model.disease_bias.copy_(torch.logit(self.memory.prevalence))

        val_mask = torch.as_tensor(split.val_mask, device=self.device)
        val_targets = torch.as_tensor(val_labels, device=self.device)[val_mask]
        config = self.config
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        best, best_state, best_epoch, history = -1.0, None, 0, []
        for epoch in range(config.max_epochs):
            self.model.train()
            losses = []
            for batch in train_drugs[torch.randperm(len(train_drugs), device=self.device)].split(config.batch_drugs):
                with torch.autocast(self.device, dtype=torch.bfloat16):
                    logits = self._forward(batch)
                loss = binary_cross_entropy_with_logits(logits.float(), labels[batch])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.detach())
            val = average_precision(self._predict()[val_mask], val_targets)
            history.append({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "val_auprc": val})
            if val > best:
                best, best_epoch = val, epoch
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            elif epoch - best_epoch >= config.patience:
                break
        self.model.load_state_dict(best_state)
        return {"val_auprc": best, "best_epoch": best_epoch, "history": history}
