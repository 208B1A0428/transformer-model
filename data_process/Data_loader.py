import pickle
import numpy as np

# Load encoded integer tokens
with open("book_tokens.pkl", "rb") as f:
    data = np.array(pickle.load(f), dtype=np.int32)

print("Total tokens:", len(data))

# Split ratio
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

print(len(train_data), len(val_data))
block_size = 128  # input context window

def get_batch(split="train", batch_size=32):
    data_split = train_data if split == "train" else val_data
    ix = np.random.randint(0, len(data_split) - block_size - 1, size=batch_size)
    x = np.stack([data_split[i:i+block_size] for i in ix])
    y = np.stack([data_split[i+1:i+block_size+1] for i in ix])
    return x, y
xb, yb = get_batch("train", batch_size=4)
print(xb.shape, yb.shape)
print("Example:", xb[0][:10], " → ", yb[0][:10])
