import torch
import pickle
import time
import sys
import os

#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#print(sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
#print(sys.path)
#print(sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),os.path.dirname((os.path.abspath(__file__))))

# Find /home/sadiq (parent of LLM)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Add /home/sadiq to sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("sys.path:", sys.path)


# -----------------------------
# 1. Select device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)




from LLM.core.embeddings import CharEmbedding
start_time = time.time()

'''input: token_ids means [3,6,19,...]
    work flow : 1.convert token_ids into tensors (token_ids). reason transformer allows only tensors token ids , not list of token ids
                2. split dataset(token_ids) as train and validate set
    output : we get the train dataset and validate set with tensors(token_ids)
'''

#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------
# Load token IDs from pickle
# ---------------------------------------------------------
#with open("book_tokens.pkl", "rb") as f:
#    token_ids = pickle.load(f)

# ---------------------------------------------------------
# Build sequences (aligned x,y pairs)
# ---------------------------------------------------------
def build_dataset(token_ids, block_size=256, device="cuda"):

    t = torch.tensor(token_ids, dtype=torch.long, device=device)

    # Make windows of (block_size + 1)
    windows = t.unfold(0, block_size + 1, 1)

    # Split into input and next-token targets
    x = windows[:, :-1]
    y = windows[:, 1:]

    return x.contiguous(), y.contiguous()


# ---------------------------------------------------------
# Usage
# ---------------------------------------------------------
# token_ids=[1,10,10]
# block_size = 256
# inputs, targets = build_dataset(token_ids, block_size)

# print("INPUT SHAPE :", inputs.shape)    # [N, 256]
# print("TARGET SHAPE:", targets.shape)   # [N, 256]

# # ---------------------------------------------------------
# # Train / Validation split
# # ---------------------------------------------------------
# split = int(0.9 * len(inputs))

# x_train = inputs[:split]
# y_train = targets[:split]

# x_val = inputs[split:]
# y_val = targets[split:]

# print(x_val[0],len(x_val[0]))
# print("Train samples:", len(x_train))
# print("Val samples  :", len(x_val))

# end_time = time.time()
# elapsed = end_time - start_time
# print(f"Execution time: {elapsed:.4f} seconds")


# ###-----------------------------------
# # Char-Embeddings
# ###------------------------------------


# model = CharEmbedding(vocab_size=81, embed_dim=128, block_size=256).to(device)

# # Example batch from your dataset
# batch_x = x_train[:32]    # (32, 256)

# emb = model(batch_x)
# #print("x_val shape : ",x_val.shape)
# print("Embedding shape:", emb.shape)
# print(emb[0])
