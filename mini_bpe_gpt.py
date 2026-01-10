import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
import os

# -------------------------
# CONFIG
# -------------------------
@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_layers: int = 2
    n_heads: int = 2
    n_embd: int = 64
    lr: float = 3e-4
    batch_size: int = 4
    epochs: int = 20

# -------------------------
# RMSNorm
# -------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(norm + self.eps)

# -------------------------
# Causal Self-Attention
# -------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_heads == 0
        self.n_heads = config.n_heads
        self.head_dim = config.n_embd // config.n_heads
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.out = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
        )

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)

# -------------------------
# Feed Forward
# -------------------------
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 4 * config.n_embd
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, hidden),
            nn.GELU(),
            nn.Linear(hidden, config.n_embd)
        )

    def forward(self, x):
        return self.net(x)

# -------------------------
# Transformer Block
# -------------------------
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = RMSNorm(config.n_embd)
        self.ff = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

# -------------------------
# GPT Model
# -------------------------
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(
            *[Block(config) for _ in range(config.n_layers)]
        )
        self.ln_f = RMSNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx

# -------------------------
# BPE Tokenizer
# -------------------------
if not os.path.exists("tokenizer.json"):
    print("Training BPE tokenizer...")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=1000, special_tokens=["<unk>"])
    with open("data.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    tokenizer.train_from_iterator(lines, trainer)
    tokenizer.save("tokenizer.json")
else:
    tokenizer = Tokenizer.from_file("tokenizer.json")

# Encode dataset
def encode(s):
    return torch.tensor(tokenizer.encode(s).ids, dtype=torch.long)

def decode(t):
    return tokenizer.decode(t.tolist())

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

data = encode(text)
train_data = data[:-1]
target_data = data[1:]

# -------------------------
# TRAINING LOOP
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
config_model = GPTConfig(vocab_size=tokenizer.get_vocab_size(), block_size=16)
model = GPT(config_model).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=config_model.lr)

print("Training tiny BPE GPT...")

for epoch in range(config_model.epochs):
    epoch_loss = 0.0
    for i in range(0, len(train_data) - config_model.block_size, config_model.batch_size):
        batch_x = []
        batch_y = []
        for b in range(config_model.batch_size):
            start = i + b
            if start + config_model.block_size >= len(train_data):
                continue
            x = train_data[start:start + config_model.block_size]
            y = target_data[start:start + config_model.block_size]
            batch_x.append(x)
            batch_y.append(y)
        if len(batch_x) == 0:
            continue
        x_batch = torch.stack(batch_x).to(device)
        y_batch = torch.stack(batch_y).to(device)
        logits, loss = model(x_batch, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}/{config_model.epochs} | avg loss {epoch_loss:.4f}")

# -------------------------
# GENERATION TEST
# -------------------------
prompt = encode("Hello").unsqueeze(0).to(device)
out = model.generate(prompt, max_new_tokens=50)
print("\nGenerated text:")
print(decode(out[0]))
