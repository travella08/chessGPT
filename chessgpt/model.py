"""
GPT: a decoder-only transformer over characters of chess games.

Shapes use B for batch, T for time (position in the sequence) and C for channels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        """(B, T, n_embd) -> (B, T, head_size)"""
        raise NotImplementedError


class MultiHeadAttention(nn.Module):
    """n_head heads side by side, concatenated and projected back to n_embd."""

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """(B, T, n_embd) -> (B, T, n_embd)"""
        raise NotImplementedError


class FeedForward(nn.Module):
    """MLP applied to every position separately: n_embd -> 4 * n_embd -> n_embd."""

    def __init__(self, n_embd):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """(B, T, n_embd) -> (B, T, n_embd)"""
        raise NotImplementedError


class Block(nn.Module):
    """Attention then MLP, each with a LayerNorm before it and a residual connection."""

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """(B, T, n_embd) -> (B, T, n_embd)"""
        raise NotImplementedError


class GPT(nn.Module):
    """Token and position embeddings, a stack of blocks, and a linear output layer."""

    def __init__(self, vocab_size, n_embd=64, n_head=4, n_layer=2, block_size=64):
        super().__init__()
        self.block_size = block_size
        raise NotImplementedError

    def forward(self, idx, targets=None):
        """
        Args:
            idx: token ids, shape (B, T) with T <= block_size
            targets: the token that follows each one, shape (B, T), or None

        Returns:
            (logits, loss): logits of shape (B, T, vocab_size), and the mean
            cross-entropy, or None when there are no targets
        """
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, generator=None):
        """
        Extend idx one sampled token at a time.

        Args:
            idx: token ids, shape (B, T)
            max_new_tokens: how many tokens to add

        Returns:
            token ids, shape (B, T + max_new_tokens)
        """
        raise NotImplementedError
