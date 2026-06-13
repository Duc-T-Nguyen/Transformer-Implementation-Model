# Transformer Model

A compact, character-level Transformer language model for learning and experimentation.

## Overview

This repository demonstrates a minimal Transformer training and generation pipeline using character-level modeling. It is intended as an educational project, showing how tokenizer, positional embeddings, causal self-attention, and autoregressive generation work together.

## Repository structure

- `config.py` — hyperparameters and model size presets (`TINY`, `SMALL`, `MEDIUM`).
- `tokenizer.py` — character tokenizer, dataset preparation, and batch sampling.
- `model.py` — Transformer implementation with embedding layers, attention blocks, and generation logic.
- `train.py` — training loop, optimizer setup, checkpoint saving/loading, and evaluation.
- `serve.py` — Flask API server to load a checkpoint and serve generation requests.
- `index.html` — simple browser UI for generating text via the local API.
- `data/input.txt` — example text corpus used for training.
- `checkpoints/` — saved tokenizer and model checkpoints.

---

## Requirements

Recommended:

- Python 3.10 or newer
- PyTorch
- Flask
- Flask-CORS

Install required packages:

```bash
python -m pip install torch flask flask-cors
```

> If you are using a GPU or Apple Silicon, install the appropriate PyTorch build from https://pytorch.org.

---

## Training the model

From the repository root, run:

```bash
python train.py --data data/input.txt --preset small
```

Common options:

- `--data`: path to the training text file
- `--preset`: `tiny`, `small`, or `medium`
- `--iters`: override the default number of training iterations

Example quick test:

```bash
python train.py --data data/input.txt --preset tiny --iters 1000
```

The script will:

- load and tokenize the text from `data/input.txt`
- split the data into training and validation sets
- build the Transformer model according to the selected preset
- train with AdamW and a cosine learning-rate schedule
- save checkpoints to `checkpoints/`
- save `tokenizer.json` to `checkpoints/`

Saved checkpoint file names include `model_best.pt` and `model_best` is the best validation model.

---

## Loading a checkpoint

Use `train.py` helper functions to load a saved checkpoint:

```python
from train import load_checkpoint

model, config = load_checkpoint("checkpoints/model_best.pt")
```

The loaded model is returned in evaluation mode and ready for generation.

---

## Generating text programmatically

Load the tokenizer and model, then decode generated token IDs:

```python
import torch
from tokenizer import Tokenizer
from train import load_checkpoint

tokenizer = Tokenizer.load("checkpoints/tokenizer.json")
model, config = load_checkpoint("checkpoints/model_best.pt")

prompt = "To be"
encoded = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
output_ids = model.generate(encoded, max_new_tokens=100, temp=0.8, top_k=40)
print(tokenizer.decode(output_ids[0].tolist()))
```

### Generate with a prompt

- `max_new_tokens`: how many characters to sample after the prompt
- `temp`: temperature for randomness (`1.0` is neutral, lower is more conservative)
- `top_k`: restrict sampling to the top K next-token scores

---

## Running the API server

Start the Flask web server with a checkpoint:

```bash
python serve.py --checkpoint checkpoints/model_best.pt --port 5000
```

API endpoints:

- `GET /api/health` — returns server health, model status, and model metadata
- `POST /api/generate` — generate text from a prompt

Example request payload for generation:

```json
{
  "prompt": "To be or not to be",
  "max_tokens": 100,
  "temperature": 0.8,
  "top_k": 40
}
```

Example `curl` call:

```bash
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"To be or not to be","max_tokens":100,"temperature":0.8,"top_k":40}'
```

---

## Using the browser UI

Open `index.html` in a browser and point the server URL to your running Flask server, for example:

```text
http://localhost:5000
```

Then enter a prompt and generate text from the model.

---

## Notes

- The project is designed for learning and experimentation, not production use.
- Ensure the prompt text only contains characters present in the tokenizer vocabulary.
- If the prompt contains unsupported characters, the server falls back to a default token vector.

---

## Troubleshooting

- If the server returns `Model not loaded`, confirm the checkpoint path is correct and the model was loaded successfully.
- If training is slow, try a smaller `preset` or reduce `--iters`.
- If the model fails to generate, verify `checkpoints/tokenizer.json` exists and matches the model vocabulary.
