from fastapi import FastAPI
from pydantic import BaseModel
import torch
from src.model import GPT, GPTConfig
from src.utils import get_tokenizer, encode, decode

app = FastAPI()
tokenizer = get_tokenizer()

device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=32,
    n_layers=2,
    n_heads=2,
    n_embd=64
)
model = GPT(config).to(device)
model.load_state_dict(torch.load("models/tiny_gpt.pt", map_location=device))
model.eval()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 50

@app.post("/generate")
def generate(req: GenerateRequest):
    input_ids = encode(tokenizer, req.prompt).unsqueeze(0).to(device)
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_new_tokens=req.max_tokens)
    text = decode(tokenizer, output_ids[0])
    return {"generated_text": text}
