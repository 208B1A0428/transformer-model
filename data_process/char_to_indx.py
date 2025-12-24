from pathlib import Path

# Load cleaned text
text = Path("clean_data.txt").read_text(encoding="utf-8")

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

def encode(s: str):
    return [stoi[c] for c in s]

def decode(ids: list):
    return ''.join([itos[i] for i in ids])
