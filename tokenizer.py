"""
tokenizer.py
Tokenizer for character-level language modeling
"""

import json 
import os
from pathlib import Path

class Tokenizer:
    def __init__(self, chars: list[str]):

        self.chars = sorted(set(chars))
        self.vocab_size = len(self.chars)

        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
    
    @classmethod
    def from_text(cls, text:str) -> "Tokenizer":
        chars = sorted(set(text))
        print(f"Number of unique characters: {len(chars)}")
        print(f"Sample of 10 unique characters if there exist more than 10 unique characters: {list(chars[:10])}{'. . .' if len(chars) > 10 else ''}")
        return cls(list(chars))
    
    @classmethod
    def from_file(cls, file_path: str) -> "Tokenizer":
        text = Path(file_path).read_text(encoding="utf-8")
        print(f"Loaded text from {file_path} with length: {len(text)} characters.")
        return cls.from_text(text)
    
    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]
    
    def decode(self, indices: list[int]) -> str:
        return "".join([self.itos[i] for i in indices])
    
    def save(self, file_path: str):
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        with open(file_path, "w") as file:
            json.dump({"chars": self.chars}, file)
        print(f"Tokenizer saved to {file_path}")
    
    @classmethod
    def load(cls, file_path: str) -> "Tokenizer":
        with open(file_path, "r") as file:
            data = json.load(file)
        return cls(data["chars"])
    
    def __repr__(self):
        return f"Tokenizer(vocab_size={self.vocab_size})"
    

def prepare_dataset(data_path: str, val_split: float = 0.1):
    import torch 
    text = Path(data_path).read_text(encoding="utf-8")
    print(f"\n Dataset: {data_path}, Total characters: {len(text)}")

    tokenizer = Tokenizer.from_text(text)
    ids = tokenizer.encode(text)
    data = torch.tensor(ids, dtype=torch.long)

    split = int(len(data) * (1 - val_split))
    train_data = data[:split]
    val_data = data[split:]

    print(f"Train data length: {len(train_data)}, Validation data length: {len(val_data)}")
    print()

    return tokenizer, train_data, val_data

def get_batch(data, batch_size: int, block_size: int, device):
    import torch
    idx = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in idx])
    y = torch.stack([data[i+1:i+block_size+1] for i in idx])
    return x.to(device), y.to(device)

if __name__ == "__main__":
    sample = "To be or not to be, that is the question."
    tok = Tokenizer.from_text(sample)
    print(tok)
 
    ids = tok.encode(sample)
    print(f"Encoded: {ids[:10]}...")
 
    decoded = tok.decode(ids)
    assert decoded == sample, "Round-trip encode/decode failed!"
    print(f"Decoded: '{decoded[:30]}...' Round-trip OK")
 
    tok.save("/tmp/test_tokenizer.json")
    tok2 = Tokenizer.load("/tmp/test_tokenizer.json")
    assert tok2.encode(sample) == ids
    print("Save/load tokenizer")
