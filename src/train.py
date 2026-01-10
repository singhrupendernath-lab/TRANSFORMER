import torch
from model import GPT, GPTConfig
from utils import get_tokenizer, encode
import os

# Config
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = get_tokenizer()
config = GPTConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=128,
    n_layers=2,
    n_heads=2,
    n_embd=64,
    batch_size=4,
    epochs=30,
    lr=3e-4
)

# Load data
with open("data/data.txt","r",encoding="utf-8") as f:
    text = f.read()
data = encode(tokenizer,text)
train_data = data[:-1]
target_data = data[1:]

# Model
model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(),lr=config.lr)

print("Training started...")

for epoch in range(config.epochs):
    epoch_loss = 0.0
    for i in range(0,len(train_data)-config.block_size,config.batch_size):
        batch_x,batch_y = [],[]
        for b in range(config.batch_size):
            start = i+b
            if start+config.block_size >= len(train_data):
                continue
            x = train_data[start:start+config.block_size]
            y = target_data[start:start+config.block_size]
            batch_x.append(x)
            batch_y.append(y)
        if len(batch_x)==0:
            continue
        x_batch = torch.stack(batch_x).to(device)
        y_batch = torch.stack(batch_y).to(device)
        logits,loss = model(x_batch,y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}/{config.epochs} | avg loss {epoch_loss:.4f}")

# Save model
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/tiny_gpt.pt", _use_new_zipfile_serialization=True)
print("Model saved to models/tiny_gpt.pt")