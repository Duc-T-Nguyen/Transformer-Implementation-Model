"""
serve.py
flask api server for transformer model

"""


import argparse
import os
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from train import get_device, load_checkpoint
from tokenizer import Tokenizer

app = Flask(__name__)
CORS(app)
model = None
tokenizer = None
config = None
device = None

def load_model(checkpoint_path: str):
    global model, tokenizer, config, device
    device = get_device()

    print(f"Checkpoint path: {checkpoint_path}")
    model, config = load_checkpoint(checkpoint_path, device)

    token_path = os.path.join(os.path.dirname(checkpoint_path), "tokenizer.json")

    if not os.path.exists(token_path):
        token_path = os.path.join("checkpoints", "tokenizer.json")
    tokenizer = Tokenizer.load(token_path)
    print(f"Tokenizer: {tokenizer}")
    print(f"Ready on device: {device}")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device),
        "vocab_size": tokenizer.vocab_size if tokenizer else None,
        "block_size": config.block_size if config else None,
        "n_layer": config.n_layer if config else None,
        "n_embed": config.n_embed if config else None,
        "n_head": config.n_head if config else None,
        })

@app.route("/api/generate", methods=["POST"])
def generate():
    if model is None or tokenizer is None:
        return jsonify({"error":"Model not loaded"}), 503
    data = request.get_json(force=True)
    prompt = data.get("prompt", "\n")
    max_tokens = min(int(data.get("max_tokens", 300)), 1000)
    temperature = float(data.get("temperature", 0.8))
    top_k = int(data.get("top_k", 40))

    encoded = [tokenizer.stoi[c] for c in prompt if c in tokenizer.stoi]
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)
    output = model.generate(idx, max_new_tokens=max_tokens, temp=temperature, top_k=top_k)
    text=tokenizer.decode(output[0].tolist())
    return jsonify({"generated": text, "prompt_len": len(encoded)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/model_best.pt")
    parser.add_argument("--port", type=int, default=5000)
    args=parser.parse_args()
    load_model(args.checkpoint)
    app.run(host="0.0.0.0", port=args.port, debug=False)