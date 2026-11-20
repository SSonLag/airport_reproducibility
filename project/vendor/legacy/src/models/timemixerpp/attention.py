"""Attention layers used by the adapted PyPOTS TimeMixer++ backbone."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RowAttention(nn.Module):
    def __init__(self, in_dim: int, q_k_dim: int) -> None:
        super().__init__()
        self.query_conv = nn.Conv2d(in_dim, q_k_dim, kernel_size=1)
        self.key_conv = nn.Conv2d(in_dim, q_k_dim, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        query = self.query_conv(x).permute(0, 2, 3, 1).reshape(
            batch * height, width, -1
        )
        key = self.key_conv(x).permute(0, 2, 1, 3).reshape(
            batch * height, -1, width
        )
        value = self.value_conv(x).permute(0, 2, 1, 3).reshape(
            batch * height, -1, width
        )
        attention = F.softmax(torch.bmm(query, key), dim=2)
        output = torch.bmm(value, attention.transpose(1, 2))
        output = output.reshape(batch, height, -1, width).permute(0, 2, 1, 3)
        return self.gamma * output + x


class ColAttention(nn.Module):
    def __init__(self, in_dim: int, q_k_dim: int) -> None:
        super().__init__()
        self.query_conv = nn.Conv2d(in_dim, q_k_dim, kernel_size=1)
        self.key_conv = nn.Conv2d(in_dim, q_k_dim, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        query = self.query_conv(x).permute(0, 3, 2, 1).reshape(
            batch * width, height, -1
        )
        key = self.key_conv(x).permute(0, 3, 1, 2).reshape(
            batch * width, -1, height
        )
        value = self.value_conv(x).permute(0, 3, 1, 2).reshape(
            batch * width, -1, height
        )
        attention = F.softmax(torch.bmm(query, key), dim=2)
        output = torch.bmm(value, attention.transpose(1, 2))
        output = output.reshape(batch, width, -1, height).permute(0, 2, 3, 1)
        return self.gamma * output + x


class ChannelMixingAttention(nn.Module):
    """PyPOTS-style multi-head attention over variables at the coarsest scale."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("coarsest scale length must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.temperature = math.sqrt(self.head_dim)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, _ = x.shape
        def split(projection: nn.Linear) -> Tensor:
            return projection(x).reshape(
                batch, channels, self.n_heads, self.head_dim
            ).transpose(1, 2)

        query, key, value = split(self.q), split(self.k), split(self.v)
        attention = torch.matmul(query / self.temperature, key.transpose(-2, -1))
        attention = self.dropout(F.softmax(attention, dim=-1))
        mixed = torch.matmul(attention, value).transpose(1, 2).reshape(batch, channels, -1)
        return self.output(mixed)

