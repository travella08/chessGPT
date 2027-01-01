import torch

from chessgpt.data import build_vocab, clean_movetext, encode, get_batch, read_pgn

GAMES = ["e4 e5", "e4 c5", "d4 d5"]

PGN = """[Event "Rated Blitz game"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 1-0

[Event "Rated Bullet game"]

1. d4 d5 0-1

[Event "Rated Classical game"]

1. e4 { [%eval 0.17] } 1... c5?! { [%eval 0.3] [%clk 0:01:00] } 2. Nf3 $1 { [%eval 0.2] } 2... d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 1/2-1/2
"""


def test_plain_game():
    assert clean_movetext("1. e4 e5 2. Nf3 Nc6 1-0") == "e4 e5 Nf3 Nc6"


def test_annotations_are_removed():
    line = "1. e4 { [%eval 0.17] } 1... c5?! { [%clk 0:01:00] } 2. Nf3 $1 *"
    assert clean_movetext(line) == "e4 c5 Nf3"


def test_check_mate_promotion_and_castling_survive():
    assert clean_movetext("30. e8=Q+ Kh7 31. O-O-O Qh2# 0-1") == "e8=Q+ Kh7 O-O-O Qh2#"


def test_read_pgn_skips_headers_and_short_games():
    games = list(read_pgn(PGN.splitlines(), max_games=10))
    assert games == [
        "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7",
        "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6",
    ]


def test_read_pgn_stops_at_max_games():
    assert len(list(read_pgn(PGN.splitlines(), max_games=1))) == 1


def test_build_vocab():
    stoi, itos = build_vocab(GAMES)
    assert stoi == {"\n": 0, " ": 1, "4": 2, "5": 3, "c": 4, "d": 5, "e": 6}
    assert itos == {0: "\n", 1: " ", 2: "4", 3: "5", 4: "c", 5: "d", 6: "e"}


def test_encode():
    stoi = {"\n": 0, " ": 1, "4": 2, "5": 3, "c": 4, "d": 5, "e": 6}
    data = encode(["e4 e5", "d4"], stoi)
    assert data.dtype == torch.long
    assert data.tolist() == [0, 6, 2, 1, 6, 3, 0, 5, 2, 0]


def test_get_batch():
    data = torch.arange(100, 150)
    x, y = get_batch(data, block_size=8, batch_size=32)
    assert x.shape == y.shape == (32, 8)
    assert torch.equal(y, x + 1)
    assert len(set(x[:, 0].tolist())) > 1


def test_get_batch_reaches_both_ends_of_the_data():
    x, y = get_batch(torch.arange(10), block_size=4, batch_size=500)
    assert x.min() == 0
    assert y.max() == 9
