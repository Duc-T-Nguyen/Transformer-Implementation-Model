"""
config.py
Configuration file for hyperparameters 
"""

from dataclasses import dataclass

@dataclass
class Config:
    # Data
    dataset: str = "shakespeare"
    data_path: str = "data/input.txt"

    # Model Architecture
    vocab_size: int = 0
    block_size: int = 256
    n_embed: int = 384
    n_head: int = 6
    n_layer: int = 6 
    dropout: float = 0.2

    # Training
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 1e-1
    grad_clip: float = 1.0
    compile: bool = False

    # Generation
    temperature: float = 8e-1
    top_k: int = 200
    max_new_tokens: int = 500

    # System
    device: str = "auto"
    seed: int = 1337
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 100

TINY = Config(
    block_size=64, n_embed=128, n_head=4, n_layer=4, dropout=0.1, batch_size=32, max_iters=5000
)

SMALL = Config(
    block_size=256, n_embed=384, n_head=6, n_layer=6, batch_size=64, max_iters=15000
)

MEDIUM = Config(
    block_size=512, n_embed=512, n_head=8, n_layer=8,batch_size=32, max_iters=30000,
)

