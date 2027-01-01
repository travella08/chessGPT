# chess-gpt

A transformer built from scratch that learns chess purely from the text of games.

The model reads moves like `e4 e5 Nf3` and predicts what comes next. It's never told the rules of chess and has no board or search. The model is benchmarked based on how often its moves are legal.

**Status:** in progress. The autograd engine and MLP come first, then the transformer, then training on [Lichess games](https://database.lichess.org/).

## Layout

```
chessgpt/
  engine.py    scalar autograd: Value and backpropagation
  nn.py        Neuron, Layer, MLP and a gradient descent loop
  data.py      Lichess PGN to move text, vocabulary and batches
  bigram.py    bigram baseline, by counting and as a one-layer network
  model.py     the GPT: attention, transformer blocks, generation
tests/
```

## Setup

```bash
pip install -e ".[dev]"
pytest
```

## Data

One early month of rated Lichess games is enough to start with:

```bash
mkdir -p data
curl -L -o data/lichess.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst
python -m chessgpt.data data/lichess.pgn.zst
```

## Credits

The autograd engine follows the design of Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).
