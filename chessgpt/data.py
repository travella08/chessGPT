"""
Turn a Lichess PGN dump into plain move text, one game per line:

    e4 e5 Nf3 Nc6 Bb5 a6

Usage:
    python -m chessgpt.data data/lichess.pgn.zst --max-games 20000
"""

import argparse
import io
import re
from pathlib import Path

import torch

GAMES_PATH = Path("data/games.txt")
END = "\n"  # marks both the start and the end of a game

COMMENT = re.compile(r"\{[^}]*\}")
NOT_A_MOVE = re.compile(r"\d+\.+|\$\d+|1-0|0-1|1/2-1/2|\*")


def clean_movetext(line):
    """Strip move numbers, comments, annotations and the result from one PGN game."""
    tokens = COMMENT.sub(" ", line).split()
    return " ".join(t.rstrip("?!") for t in tokens if not NOT_A_MOVE.fullmatch(t))


def read_pgn(lines, max_games, min_moves=10):
    """Yield cleaned games, skipping those shorter than min_moves half-moves."""
    count = 0
    for line in lines:
        if count == max_games:
            return
        if not line.strip() or line.startswith("["):
            continue
        game = clean_movetext(line)
        if len(game.split()) >= min_moves:
            count += 1
            yield game


def load_games(path=GAMES_PATH, limit=None):
    """List of games, each a string of moves separated by spaces."""
    with open(path) as f:
        games = [line.strip() for line in f]
    return games[:limit]


def build_vocab(games):
    """
    Args:
        games: list of strings

    Returns:
        (stoi, itos): dict from character to index, dict from index to character.
        END has index 0, the other characters follow in sorted order.
    """
    chars = sorted(set("".join(games)))
    stoi = {END: 0}
    for i, ch in enumerate(chars):
        stoi[ch] = i + 1

    itos = {}
    for ch, i in stoi.items():
        itos[i] = ch

    return stoi, itos


def encode(games, stoi):
    """
    Join games into one long sequence of token ids, with END before, between
    and after them.

    Args:
        games: list of strings
        stoi: dict from character to index

    Returns:
        1D tensor of dtype torch.long
    """
    ids = [stoi[END]]
    for game in games:
        for c in game:
            ids.append(stoi[c])
        ids.append(stoi[END])
    return torch.tensor(ids, dtype=torch.long)


def get_batch(data, block_size, batch_size, generator=None):
    """
    Random chunks of data, with targets shifted one position to the right.

    Args:
        data: 1D tensor of token ids
        block_size: length of each chunk
        batch_size: number of chunks
        generator: torch.Generator, for repeatable batches

    Returns:
        (x, y), both of shape (batch_size, block_size), where y[b, t] is the
        token that follows x[b, t] in data
    """
    raise NotImplementedError


def main():
    import zstandard

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--out", type=Path, default=GAMES_PATH)
    parser.add_argument("--max-games", type=int, default=20_000)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(args.pgn, "rb") as raw, open(args.out, "w") as out:
        stream = zstandard.ZstdDecompressor().stream_reader(raw)
        for game in read_pgn(io.TextIOWrapper(stream, encoding="utf-8"), args.max_games):
            out.write(game + "\n")
            count += 1
    print(f"wrote {count:,} games to {args.out}")


if __name__ == "__main__":
    main()
