# Transformer Model

A compact character-level Transformer language model for educational experimentation and small-scale text generation.

## Overview

This repository implements a minimal Transformer-based language model designed for character-level modeling. It is intended as a learning project to demonstrate the core pieces of a Transformer training pipeline:

- data preparation and tokenization
- positional embeddings and self-attention
- transformer blocks with residual connections
- autoregressive text generation
- training with AdamW and cosine learning rate scheduling

The model is small enough to run on CPU, GPU, or Apple Silicon, and the code is intentionally simple so you can inspect and modify each component.

## Structure

- `config.py` — model and training hyperparameters stored in a `Config` dataclass with presets for `TINY`, `SMALL`, and `MEDIUM` model sizes.
- `tokenizer.py` — character-level tokenizer, dataset preparation, and batch sampling.
- `model.py` — Transformer architecture implementation including embedding, causal self-attention, feed-forward layers, and generation.
- `train.py` — training loop, checkpoint saving/loading, and evaluation utilities.
- `data/input.txt` — example training corpus used for character-level language modeling.
- `checkpoints/` — directory for saved tokenizer and model checkpoints.

## Conceptual

The project is built to illustrate how a Transformer can learn to predict the next character in a text sequence. It is not a production-scale model, but it demonstrates the key ideas behind autoregressive generation:

- Characters are converted to numeric tokens using a shared vocabulary.
- Each token is embedded and combined with positional embeddings.
- Causal self-attention ensures the model only attends to previous tokens.
- Transformer blocks stack attention and feed-forward layers with layer normalization.
- Training minimizes cross-entropy loss to predict the next character in a sequence.
- The model can then generate text one token at a time using its own predictions.

## Requirements

- Python 3.10+ recommended
- PyTorch installed

Install dependencies with pip if needed:

```bash
python -m pip install torch
```

## How to Execute

Run the training script from the repository root:

```bash
python train.py --data data/input.txt --preset small
```

Optional arguments:

- `--data`: path to the training text file
- `--preset`: model size preset (`tiny`, `small`, or `medium`)
- `--iters`: override the default number of training iterations

Example with fewer iterations for quick tests:

```bash
python train.py --data data/input.txt --preset tiny --iters 1000
```

During training, checkpoints are saved to `checkpoints/`, and `tokenizer.json` is also stored there.

## Load Checkpoint

Use the `load_checkpoint` function in `train.py` to restore a saved model:

```python
from train import load_checkpoint
model, config = load_checkpoint("checkpoints/model_best.pt")
```

The loaded model is returned in evaluation mode and can be used for generation.

## Generating Text

After loading a model, generate new text with the `generate` method in `model.py`:

```python
import torch
from train import load_checkpoint

model, config = load_checkpoint("checkpoints/model_best.pt")
start = torch.tensor([[0]], dtype=torch.long)  # example start token index
output = model.generate(start, max_new_tokens=100, temp=1.0, top_k=40)
print(output)
```

To convert output token IDs back to text, load the tokenizer from `checkpoints/tokenizer.json` and call `decode`.