import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import time
import os
from tqdm import tqdm
import sys
# Find /home/sadiq (parent of LLM)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Add /home/sadiq to sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


import pickle
from LLM.core.gpt_model import GPT   # import your model
from LLM.data_process.seq_split import build_dataset

# ---------------------------------------------------------
# DATASET WRAPPER
# ---------------------------------------------------------
class CharDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ---------------------------------------------------------
# TRAIN FUNCTION
# ---------------------------------------------------------
def train_gpt(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    epochs=10,
    grad_clip=1.0,
    use_fp16=True,
    save_every=1,
):

    scaler = GradScaler(enabled=use_fp16)

    for epoch in range(1, epochs + 1):

        model.train()
        total_loss = 0
        start = time.time()


        train_bar = tqdm(
                    train_loader,
                    desc=f"Epoch {epoch}/{epochs} [TRAIN]",
                    leave=False
                )
        for x, y in train_bar:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            # FP16 training
            with autocast(enabled=use_fp16):
                loss, _ = model(x, targets=y)

            scaler.scale(loss).backward()

            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Time: {time.time() - start:.2f}s"
        )

        # Save model
        if epoch % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/gpt_epoch_{epoch}.pt")
            print(f"✔ Saved checkpoint: gpt_epoch_{epoch}.pt")



# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------
@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    total_loss = 0

    val_bar = tqdm(val_loader, desc="[VAL]", leave=False)

    for x, y in val_bar:
        x = x.to(device)
        y = y.to(device)
        loss, _ = model(x, targets=y)
        total_loss += loss.item()
    return total_loss / len(val_loader)


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on:", device)

    # ---------------------------------------------------------
    # Load token IDs from pickle
    # ---------------------------------------------------------
    with open("../data_process/book_tokens.pkl", "rb") as f:
        token_ids = pickle.load(f)

    block_size = 256
    inputs, targets = build_dataset(token_ids, block_size)

    print("INPUT SHAPE :", inputs.shape)    # [N, 256]
    print("TARGET SHAPE:", targets.shape)   # [N, 256]

    # ---------------------------------------------------------
    # Train / Validation split
    # ---------------------------------------------------------
    split = int(0.9 * len(inputs))

    x_train = inputs[:split]
    y_train = targets[:split]

    x_val = inputs[split:]
    y_val = targets[split:]
    
    # Dataset + DataLoader
    batch_size = 32

    train_ds = CharDataset(x_train, y_train)
    val_ds   = CharDataset(x_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size)

    # Hyperparameters
    vocab_size = 81 
    learning_rate = 3e-4

    model = GPT(
        vocab_size=vocab_size,
        max_seq_len=256,
        embed_dim=128,
        n_layers=4,
        n_heads=4
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # TRAIN
    train_gpt(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        epochs=20,
        use_fp16=True,   # L4 supports mixed precision
        grad_clip=1.0,
    )

    print("Training complete.")
