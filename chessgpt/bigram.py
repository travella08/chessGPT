"""
Bigram character model of chess games, trained two ways: by counting, and as
a one-layer neural network. Follows part 1 of Andrej Karpathy's makemore.
"""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from chessgpt.data import load_games

games = load_games(limit=1000)

chars = sorted(list(set("".join(games))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
V = len(stoi)

N = torch.zeros((V, V), dtype=torch.int32)
for game in games:
    chs = ["."] + list(game) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1

plt.figure(figsize=(16, 16))
plt.imshow(N, cmap="Blues")
for i in range(V):
    for j in range(V):
        plt.text(j, i, itos[i] + itos[j], ha="center", va="bottom", color="gray")
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color="gray", fontsize=7)
plt.axis("off")
plt.savefig("data/bigram_counts.png", bbox_inches="tight")

P = (N + 1).float()
P /= P.sum(1, keepdim=True)

log_likelihood = 0.0
n = 0
for game in games:
    chs = ["."] + list(game) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        log_likelihood += torch.log(P[stoi[ch1], stoi[ch2]])
        n += 1
print(f"counting: loss {-log_likelihood.item() / n:.4f}")

g = torch.Generator().manual_seed(2147483647)
for _ in range(3):
    out = []
    ix = 0
    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        if ix == 0:
            break
        out.append(itos[ix])
    print("".join(out)[:100])

xs, ys = [], []
for game in games:
    chs = ["."] + list(game) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
xenc = F.one_hot(xs, num_classes=V).float()

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((V, V), generator=g, requires_grad=True)

for k in range(200):
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)
    loss = -probs[torch.arange(num), ys].log().mean() + 0.01 * (W**2).mean()

    W.grad = None
    loss.backward()

    W.data += -50 * W.grad

    if k % 20 == 0 or k == 199:
        print(f"network: step {k:3d} loss {loss.item():.4f}")

g = torch.Generator().manual_seed(2147483647)
for _ in range(3):
    out = []
    ix = 0
    while True:
        logits = F.one_hot(torch.tensor([ix]), num_classes=V).float() @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdim=True)
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        if ix == 0:
            break
        out.append(itos[ix])
    print("".join(out)[:100])
