"""
model.py
Transformer model for character-level language modeling
"""

import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class PositionalEncoding(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.pos_emb = nn.Embedding(config.block_size, config.n_embed)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(seq_len, device=device).unsqueeze(0) 
        return self.pos_emb(positions)
    

class CasualSelfAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embed % config.n_head == 0, f"n_embed ({config.n_embed}) must be divisible by n_head ({config.n_head})"

        self.n_head = config.n_head
        self.n_embed = config.n_embed
        self.head_dim = config.n_embed // config.n_head
        self.dropout = config.dropout
        self.c_attn = nn.Linear(config.n_embed, 3*config.n_embed, bias=False)
        self.c_proj = nn.Linear(config.n_embed, config.n_embed, bias=False)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size)).view(1,1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B,T,C = x.shape
        qkv = self.c_attn(x)
        q,k,v = qkv.split(self.n_embed, dim=2)
        def split_heads(tensor):
            return tensor.view(B,T, self.n_head, self.head_dim).transpose(1,2)
        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        scale = 1.0/ math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2,-1)) * scale
        scores = scores.masked_fill(self.mask[:,:,:T,:T] == 0, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attention_dropout(attn_weights)

        atten_output = attn_weights @ v
        output = atten_output.transpose(1,2).contiguous().view(B,T,C)
        return self.residual_dropout(self.c_proj(output))
    
class FeedForward(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(config.n_embed, 4*config.n_embed), nn.GELU(), nn.Linear(4*config.n_embed, config.n_embed, bias=False), nn.Dropout(config.dropout))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return self.net(x)

class TransformerBLK(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.lnone = nn.LayerNorm(config.n_embed)
        self.lntwo = nn.LayerNorm(config.n_embed)
        self.attn = CasualSelfAttention(config)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x=x+ self.attn(self.lnone(x))
        x=x+self.ffn(self.lntwo(x))
        return x

class MiniChatBot(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config 
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embed)
        self.pos_enc = PositionalEncoding(config)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBLK(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embed)
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2*config.n_layer))
        print(f"Model initialized: {self.num_parameters()} parameters")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None) -> torch.Tensor:
        B,T=idx.shape
        device = idx.device
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"
        token_embeddings = self.token_emb(idx)
        pos_embeddings = self.pos_enc(T, device)
        x=self.emb_dropout(token_embeddings + pos_embeddings)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temp: float = 1.0, top_k: int = 0) -> torch.Tensor:
        training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_conditional = idx[:,-self.config.block_size:]
            logits, _ = self(idx_conditional)
            logits = logits[:,-1,:] / temp
            if top_k > 0:
                top_k = min(top_k, logits.size(-1))
                top_k_values, _ = torch.topk(logits, top_k)
                min_value = top_k_values[:,[-1]]
                logits = logits.masked_fill(logits < min_value, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)
        self.train(training)
        return idx
        

if __name__ == "__main__":
    cfg = Config(vocab_size=65, block_size=64, n_embed=128, n_head=4, n_layer=3)
    model = MiniChatBot(cfg)
    print(model)
 
    # Test forward pass
    x = torch.randint(0, 65, (4, 64))
    y = torch.randint(0, 65, (4, 64))
    logits, loss = model(x, y)
 
    print(f"\nInput shape:  {x.shape}")
    print(f"Logits shape: {logits.shape}") 
    print(f"Loss: {loss.item():.4f}")  
    # Test generation
    prompt = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=20, temp=0.8, top_k=40)
    print(f"Generated {out.shape[1]} tokens")
 

