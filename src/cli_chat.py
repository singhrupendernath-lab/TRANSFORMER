import torch
from model import GPT, GPTConfig
from utils import get_tokenizer, encode, decode

# -------------------------
# LOAD MODEL & TOKENIZER
# -------------------------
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

model = GPT(config).to(device)
model.load_state_dict(
    torch.load("models/tiny_gpt.pt", map_location=device)
)
model.eval()

print("\nAI Smart IVR CLI Test")
print("Type 'exit' to quit\n")

# -------------------------
# CHAT LOOP
# -------------------------
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        print("AI: Thank you for calling. Goodbye.")
        break

    # IVR-style prompt (VERY IMPORTANT)
    prompt = f"User: {user_input}\nAssistant:"

    input_ids = encode(tokenizer, prompt).unsqueeze(0).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=80
        )

    response = decode(tokenizer, output_ids[0])

    # Extract only assistant response
    if "Assistant:" in response:
        response = response.split("Assistant:")[-1].strip()
    for stop_token in ["User:", "\n"]:
     if stop_token in response:
        response = response.split(stop_token)[0].strip()
    
    response = response.split("Assistant:")[-1].strip()
    print(f"AI: {response}\n")
