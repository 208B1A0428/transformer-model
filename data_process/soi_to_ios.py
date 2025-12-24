from pathlib import Path
import pickle
from pathlib import Path
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
def convert_stoi_itos(text):
    # Create sorted list of unique characters
    chars = sorted(list(set(text)))

    # Vocabulary size
    vocab_size = len(chars)
    print("Unique characters:", vocab_size)
    print(chars)

    # Character to ID
    stoi = {ch: i for i, ch in enumerate(chars)}

    # ID to Character
    itos = {i: ch for i, ch in enumerate(chars)}

    return stoi, itos



BASE_DIR = Path(__file__).resolve().parent
text_path = BASE_DIR / "clean_data.txt"

text = text_path.read_text(encoding="utf-8")



# Load cleaned text
#text = Path("clean_data.txt").read_text(encoding="utf-8")

# Build mappings
stoi, itos = convert_stoi_itos(text)


def encode(s: str):
    return [stoi[c] for c in s]
'''
def encode(text):
    return torch.tensor(
        [[stoi[c] for c in text if c in stoi]],
        dtype=torch.long,
        device=device
    )
'''
def decode(ids: list):
    return ''.join([itos[i] for i in ids])
'''

def decode(ids):
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()   # convert tensor → Python list
    return ''.join(itos[i] for i in ids)
'''
# Encode full dataset
encoded_data = encode(text)
print("Total tokens:", len(encoded_data))

# Save encoded tokens for later training
with open("book_tokens.pkl", "wb") as f:
    pickle.dump(encoded_data, f)

with open("stoi.pkl", "wb") as f:
    pickle.dump(stoi, f)

with open("itos.pkl", "wb") as f:
    pickle.dump(itos, f)



# Test round-trip encode → decode
sample = text[:200]
encoded = encode(sample)
decoded = decode(encoded)

print("Original:", sample)
print("Decoded :", decoded)
print("Match  :", sample == decoded)
