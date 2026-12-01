"""Mean-pooled trainable embedding classifier."""
import torch
from torch import nn


class MeanPooledBaseline(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, dropout=0.3, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding_dim, embedding_dim),
                                        nn.ReLU(), nn.Dropout(dropout), nn.Linear(embedding_dim, num_classes))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad(): self.embedding.weight[0].zero_()
        for module in self.classifier:
            if isinstance(module, nn.Linear): nn.init.xavier_uniform_(module.weight); nn.init.zeros_(module.bias)

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(-1)
        embedded = self.embedding(tokens)
        pooled = (embedded * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)
