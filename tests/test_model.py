import math

import pytest
import torch
import torch.nn.functional as F

from chessgpt.model import GPT, Block, FeedForward, Head, MultiHeadAttention


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(1337)


def test_head_matches_pytorch():
    head = Head(n_embd=16, head_size=8, block_size=10)
    x = torch.randn(2, 6, 16)
    q, k, v = head.query(x), head.key(x), head.value(x)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = head(x)
    assert out.shape == (2, 6, 8)
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize(
    "make",
    [
        lambda: MultiHeadAttention(n_embd=16, n_head=4, block_size=10),
        lambda: FeedForward(n_embd=16),
        lambda: Block(n_embd=16, n_head=4, block_size=10),
    ],
    ids=["attention", "feedforward", "block"],
)
def test_shape_and_causality(make):
    layer = make()
    x = torch.randn(2, 6, 16)
    changed = x.clone()
    changed[:, 4:] = torch.randn(2, 2, 16)
    out = layer(x)
    assert out.shape == x.shape
    assert torch.allclose(out[:, :4], layer(changed)[:, :4], atol=1e-6)


def test_gpt_shapes_and_initial_loss():
    model = GPT(vocab_size=29, n_embd=32, n_head=4, n_layer=2, block_size=16)
    idx = torch.randint(29, (8, 16))
    logits, loss = model(idx, torch.randint(29, (8, 16)))
    assert logits.shape == (8, 16, 29)
    assert abs(loss.item() - math.log(29)) < 1.0
    assert model(idx[:, :5])[1] is None


def test_gpt_knows_positions():
    model = GPT(vocab_size=5, n_embd=16, n_head=2, n_layer=1, block_size=8)
    logits, _ = model(torch.zeros(1, 8, dtype=torch.long))
    assert not torch.allclose(logits[0, 0], logits[0, 5], atol=1e-4)


def test_generate():
    model = GPT(vocab_size=5, n_embd=16, n_head=2, n_layer=1, block_size=8)
    start = torch.zeros(2, 3, dtype=torch.long)
    out = model.generate(start, max_new_tokens=20)
    assert out.shape == (2, 23)
    assert torch.equal(out[:, :3], start)
    assert out.max() < 5


def test_gpt_learns_a_pattern():
    model = GPT(vocab_size=4, n_embd=32, n_head=2, n_layer=1, block_size=12)
    data = torch.tensor([0, 1, 2, 0, 1, 3] * 4)
    x, y = data[None, :12], data[None, 1:13]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(150):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1
