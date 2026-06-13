"""
train.py
Training loop for character-level language modeling using a Transformer architecture
"""

import os
import math
import torch
import time
from config import Config, TINY, SMALL, MEDIUM
from tokenizer import Tokenizer, get_batch, prepare_dataset
from model import MiniChatBot

def get_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
        
@torch.no_grad()
def estimate_loss(model: MiniChatBot, train_data, validation_data, config: Config, device) -> dict: 
    model.eval()
    output = {}
    splits = {"train": train_data, "validation": validation_data}

    for split, data in splits.items():
        losses = torch.zeros(config.eval_iters)
        for i in range(config.eval_iters):
            x,y = get_batch(data, config.batch_size, config.block_size, device)
            _, loss = model(x,y)
            losses[i] = loss.item()
        output[split] = losses.mean().item()
    model.train()
    return output

def cosine_lr_schedule(config: Config, step: int) -> float:
    warmup_iters = config.max_iters // 10
    min_learning = config.learning_rate / 10
    if step < warmup_iters:
        return config.learning_rate * (step +1) / warmup_iters
    if step > config.max_iters:
        return min_learning
    progress = (step - warmup_iters) / max(config.max_iters - warmup_iters, 1)
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning + coefficient * (config.learning_rate - min_learning)

def train(config: Config, data_path: str = None):
    if config is None:
        config = Config()
    if data_path is not None:
        config.data_path = data_path 

    torch.manual_seed(config.seed)
    device = get_device(config.device)
    print(f"--Model training--")
    print(f"Device: {device}")
    print(f"Data path: {config.data_path}")
    print(f"Block size: {config.block_size}")
    print(f"Batch size: {config.batch_size}")
    print(f"Max iterations: {config.max_iters}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"n_embed: {config.n_embed}")
    print(f"n_head: {config.n_head}")
    print(f"n_layer: {config.n_layer}")
    print(f"Dropout: {config.dropout}")

    tokenizer, train_data, validation_data = prepare_dataset(config.data_path)
    config.vocab_size = tokenizer.vocab_size

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    tokenizer.save(os.path.join(config.checkpoint_dir, "tokenizer.json"))
    model = MiniChatBot(config).to(device)


    if config.compile and hasattr(torch,"compile"):
        print("--Compiling the model--")
        model = torch.compile(model)
    decay_parameters = []
    no_decay_parameters = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.dim() >= 2:
                decay_parameters.append(parameter)
            else:
                no_decay_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": config.weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    best_val_loss = float("inf")
    train_losses = []
    validation_losses = []
    t0 = time.time()

    print("--Starting training--")

    for step in range(config.max_iters + 1):
        if step % config.eval_interval == 0:
            losses = estimate_loss(model, train_data, validation_data, config, device)
            elapsed = time.time() - t0
            print(f"step {step:5d}/{config.max_iters} | "f"train {losses['train']:.4f} | "f"val {losses['validation']:.4f} | "f"time {elapsed:.1f}s")
            train_losses.append(losses["train"])
            validation_losses.append(losses["validation"])
            if losses["validation"] < best_val_loss:
                best_val_loss = losses["validation"]
                _save_checkpoint(model, optimizer, tokenizer, config, step, losses, "best")
        if step == config.max_iters:
            break
        learning_rate = cosine_lr_schedule(config, step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate
        x, y = get_batch(train_data, config.batch_size, config.block_size, device)
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

    total_time = time.time() - t0
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total time: {total_time/60:.1f} mins")
    return model, tokenizer, {"train": train_losses, "val": validation_losses}

def _save_checkpoint(model, optimizer, tokenizer, config, step, losses, tag):
    path = os.path.join(config.checkpoint_dir, f"model_{tag}.pt")
    torch.save({"step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "config": config, "val_loss": losses.get("validation"),"train_loss": losses.get("train")}, path)
    print(f"checkpoint saved: {path}")

def load_checkpoint(path: str, device=None):
    if device is None:
        device = get_device()
    checkpt = torch.load(path, map_location=device, weights_only=False)
    config = checkpt["config"]

    model = MiniChatBot(config).to(device)
    model.load_state_dict(checkpt["model_state_dict"])
    model.eval()

    print(f"load checkpoint from step: {checkpt['step']}")
    val_loss = checkpt.get('val_loss')
    print(f"Validation loss: {val_loss:.4f}" if val_loss is not None else "Validation loss: None")

    return model, config

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train miniGPT")
    parser.add_argument("--data", type=str, default="data/input.txt", help="Path to training text file")
    parser.add_argument("--preset", type=str, default="small", choices=["tiny", "small", "medium"],help="Model size preset")
    parser.add_argument("--iters", type=int, default=None, help="Override max_iters")
    args = parser.parse_args()
 
    from config import TINY, SMALL, MEDIUM
    preset = {"tiny": TINY, "small": SMALL, "medium": MEDIUM}[args.preset]
 
    if args.iters:
        preset.max_iters = args.iters
    train(preset, args.data)