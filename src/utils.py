import torch
from tokenizers import Tokenizer
import os

# Load or train BPE tokenizer
def get_tokenizer(data_file="data/data.txt"):
    if not os.path.exists("tokenizer/tokenizer.json"):
        from tokenizers import models, pre_tokenizers, trainers
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(vocab_size=1000, special_tokens=["<unk>"])
        with open(data_file,"r",encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        tokenizer.train_from_iterator(lines,trainer)
        os.makedirs("tokenizer",exist_ok=True)
        tokenizer.save("tokenizer/tokenizer.json")
    else:
        tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")
    return tokenizer

def encode(tokenizer, text):
    return torch.tensor(tokenizer.encode(text).ids,dtype=torch.long)

def decode(tokenizer, ids):
    text= tokenizer.decode(ids.tolist())
   #text = text.replace(" ", "")
    return text
