"""FiLM-modulated Temporal Convolutional Network (FiLM-TCN) for parameter generalization.

Allows conditioning the causal temporal blocks on external scalars (e.g. forcing amplitude a)
via Feature-wise Linear Modulation (FiLM):
    y_mod = (1 + gamma(a)) * y + beta(a)

Key properties:
  1. Strict backward compatibility: with cond=None or at zero-init, outputs match
     standard TCNDrift exactly.
  2. Exact match between full-sequence forward() and streaming cached_forward().
  3. Differentiable conditioning parameters for end-to-end training.
"""
from __future__ import annotations

import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FiLMCausalTemporalBlock(nn.Module):
    """Left-padded dilated convolution with FiLM conditioning and skip connection."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, activation: str,
                 cond_dim: int = 0):
        super().__init__()
        self.channels = channels
        self.left_padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.activation = {"silu": nn.SiLU, "gelu": nn.GELU,
                           "relu": nn.ReLU, "tanh": nn.Tanh}[activation]()
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.film_proj = nn.Linear(cond_dim, 2 * channels)
            # Zero-init ensures identity modulation at initialization: gamma=0, beta=0
            nn.init.zeros_(self.film_proj.weight)
            nn.init.zeros_(self.film_proj.bias)
        else:
            self.film_proj = None

    def forward(self, sequence: Tensor, cond_emb: Tensor | None = None) -> Tensor:
        """sequence: (B, C, T) or (..., C, T); cond_emb: (B, cond_dim) or None."""
        padded = F.pad(sequence, (self.left_padding, 0))
        y = self.convolution(padded)
        if self.film_proj is not None and cond_emb is not None:
            # cond_emb shape: (B, cond_dim) -> film: (B, 2*C)
            # Reshape to broadcast over time: (B, C, 1)
            film = self.film_proj(cond_emb)
            gamma, beta = film.chunk(2, dim=-1)
            while gamma.ndim < y.ndim:
                gamma = gamma.unsqueeze(-1)
                beta = beta.unsqueeze(-1)
            y = (1.0 + gamma) * y + beta
        return sequence + self.activation(y)


class FiLMTCNDrift(nn.Module):
    """TCN drift architecture with optional FiLM conditioning on forcing amplitude."""

    def __init__(self, dimension: int, channels: int, kernel_size: int,
                 dilations: Sequence[int], activation: str,
                 input_dimension: int | None = None,
                 cond_dim: int = 1, film_hidden_dim: int = 32):
        super().__init__()
        self.dimension = dimension
        self.channels = channels
        self.input_dimension = input_dimension or 2 * dimension
        self.cond_dim = cond_dim
        self.film_hidden_dim = film_hidden_dim

        if cond_dim > 0:
            self.cond_net = nn.Sequential(
                nn.Linear(cond_dim, film_hidden_dim),
                nn.SiLU(),
                nn.Linear(film_hidden_dim, film_hidden_dim),
            )
            block_cond_dim = film_hidden_dim
        else:
            self.cond_net = None
            block_cond_dim = 0

        self.input_conv = nn.Conv1d(self.input_dimension, channels, 1)
        self.blocks = nn.ModuleList([
            FiLMCausalTemporalBlock(channels, kernel_size, dilation, activation, cond_dim=block_cond_dim)
            for dilation in dilations
        ])
        self.output_conv = nn.Conv1d(channels, dimension, 1)

    def _embed_cond(self, cond: Tensor | None) -> Tensor | None:
        if self.cond_net is None or cond is None:
            return None
        if cond.ndim == 1:
            cond = cond.unsqueeze(-1)
        return self.cond_net(cond)

    def sequence_output(self, sequence: Tensor, cond: Tensor | None = None) -> Tensor:
        """Process sequence [..., time, input_dimension] -> [..., time, dimension]."""
        if sequence.ndim < 2 or sequence.shape[-1] != self.input_dimension:
            raise ValueError(f"TCN input must have shape [..., time, {self.input_dimension}]")
        leading = sequence.shape[:-2]
        length = sequence.shape[-2]
        # Reshape to (Batch, input_dim, length)
        flat_seq = sequence.reshape(-1, length, self.input_dimension).transpose(1, 2)
        cond_emb = None
        if cond is not None and self.cond_net is not None:
            flat_cond = cond.reshape(-1, self.cond_dim) if cond.ndim > 1 else cond
            if flat_cond.shape[0] != flat_seq.shape[0]:
                flat_cond = flat_cond.expand(flat_seq.shape[0], -1)
            cond_emb = self._embed_cond(flat_cond)

        x = self.input_conv(flat_seq)
        for block in self.blocks:
            x = block(x, cond_emb=cond_emb)
        output = self.output_conv(x).transpose(1, 2)
        return output.reshape(*leading, length, self.dimension)

    def forward(self, sequence: Tensor, cond: Tensor | None = None) -> Tensor:
        """Returns the last time-step prediction [..., dimension]."""
        return self.sequence_output(sequence, cond=cond)[..., -1, :]

    def cached_forward(self, sequence: Tensor, buffers=None, cond: Tensor | None = None):
        """Streaming cached forward for fast autonomous rollouts."""
        leading = sequence.shape[:-2]
        cond_emb = self._embed_cond(cond) if cond is not None else None

        x = F.linear(sequence, self.input_conv.weight[..., 0], self.input_conv.bias)
        updated = []
        for index, block in enumerate(self.blocks):
            padding = block.left_padding
            if buffers is None:
                prefix = x.new_zeros((*leading, padding, x.shape[-1]))
            else:
                prefix = buffers[index]
            combined = torch.cat((prefix, x), dim=-2)
            taps = combined.unfold(-2, padding + 1, 1)[..., ::block.convolution.dilation[0]]
            y = F.linear(taps.flatten(-2), block.convolution.weight.flatten(1),
                         block.convolution.bias)
            if block.film_proj is not None and cond_emb is not None:
                film = block.film_proj(cond_emb)
                gamma, beta = film.chunk(2, dim=-1)
                # Align dimensions with y: [..., time_window, channels] or [..., channels]
                while gamma.ndim < y.ndim:
                    gamma = gamma.unsqueeze(-2)
                    beta = beta.unsqueeze(-2)
                y = (1.0 + gamma) * y + beta
            updated.append(combined[..., -padding:, :] if padding else
                           combined[..., :0, :])
            x = x + block.activation(y)

        output = F.linear(x[..., -1, :], self.output_conv.weight[..., 0],
                          self.output_conv.bias)
        return output, tuple(updated)

    def zero_output(self) -> None:
        """Zero out the final convolution for identity/zero-drift initialization."""
        with torch.no_grad():
            self.output_conv.weight.zero_()
            self.output_conv.bias.zero_()
