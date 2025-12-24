import torch
import pickle
import os
import sys

# Find /home/sadiq (parent of LLM)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Add /home/sadiq to sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from LLM.core.gpt_model import GPT
#from LLM.data_process.soi_to_ios import encode,decode

# ---------------------------------------------------------
# LOAD CHAR <-> ID MAPPINGS
# ---------------------------------------------------------
'''
with open("char_to_idx.pkl", "rb") as f:
    char_to_idx = pickle.load(f)

with open("idx_to_char.pkl", "rb") as f:
    idx_to_char = pickle.load(f)
'''
vocab_size = 81

# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------
model = GPT(
    vocab_size=vocab_size,
    max_seq_len=256,
    embed_dim=128,
    n_layers=4,
    n_heads=4
).to(device)

ckpt = "checkpoints/gpt_epoch_20.pt"  # GOOD checkpoint (avoid late overfitting)
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()

# ---------------------------------------------------------
# ENCODE PROMPT
# ---------------------------------------------------------
'''
def encode(text):
    return torch.tensor(
        [[char_to_idx[c] for c in text if c in char_to_idx]],
        dtype=torch.long,
        device=device
    )

def decode(token_ids):
    return "".join(idx_to_char[i] for i in token_ids)
'''


# ---------------------------------------------------------
# LOAD STOI / ITOS (created during tokenization)
# ---------------------------------------------------------
with open("../data_process/stoi.pkl", "rb") as f:
    stoi = pickle.load(f)

with open("../data_process/itos.pkl", "rb") as f:
    itos = pickle.load(f)


# ---------------------------------------------------------
# ENCODE PROMPT (for generation)
# ---------------------------------------------------------
def encode(text: str):
    ids = [stoi[c] for c in text if c in stoi]
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    # shape: (1, T)

# ---------------------------------------------------------
# DECODE MODEL OUTPUT
# ---------------------------------------------------------
def decode(ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    return "".join(itos[i] for i in ids)


# ---------------------------------------------------------
# GENERATE TEXT
# ---------------------------------------------------------
prompt = "I remember the day"
idx = encode(prompt)

with torch.no_grad():
    out = model.generate(idx, max_new_tokens=500)

generated_text = decode(out[0].tolist())

print("\n--- GENERATED TEXT ---\n")
print(generated_text)
