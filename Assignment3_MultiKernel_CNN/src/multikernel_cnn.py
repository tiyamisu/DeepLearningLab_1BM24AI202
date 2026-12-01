"""Parallel multi-kernel 1D convolution classifier."""
import torch
from torch import nn
import torch.nn.functional as F


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, filters=128, kernels=(3, 4, 5), dropout=0.3, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.kernels = tuple(kernels)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_dim, filters, k) for k in self.kernels)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters * len(self.kernels), num_classes)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad(): self.embedding.weight[0].zero_()
        for conv in self.convolutions: nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu"); nn.init.zeros_(conv.bias)
        nn.init.xavier_uniform_(self.classifier.weight); nn.init.zeros_(self.classifier.bias)

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        pooled = []
        lengths = tokens.ne(0).sum(1)
        for kernel, conv in zip(self.kernels, self.convolutions):
            # Symmetric padding handles short inputs and preserves token alignment.
            left = (kernel - 1) // 2
            right = kernel - 1 - left
            branch = F.relu(conv(F.pad(x, (left, right))))
            valid = (lengths + left + right - kernel + 1).clamp(min=1)
            positions = torch.arange(branch.shape[-1], device=tokens.device).unsqueeze(0)
            branch = branch.masked_fill(positions.unsqueeze(1) >= valid[:, None, None], float("-inf"))
            pooled.append(branch.max(dim=2).values)
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))
