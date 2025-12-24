import torch
import torch.nn as nn
import torch.nn.functional as F

from LLM.core.embeddings import CharEmbedding

# ---------------------------------------------------------
# USE YOUR EXISTING MODULES
# ---------------------------------------------------------
# from your_project.char_embedding import CharEmbedding
# from your_project.transformer_block import TransformerBlock

# For demonstration, I include the same names:
# (Remove these lines if you import real ones)

# class CharEmbedding(nn.Module):
#     def __init__(self, vocab_size, embed_dim, max_seq_len):
#         super().__init__()
#         self.token_embed = nn.Embedding(vocab_size, embed_dim)
#         self.pos_embed   = nn.Embedding(max_seq_len, embed_dim)

#     def forward(self, idx):
#         B, T = idx.shape
#         tok = self.token_embed(idx)
#         pos_ids = torch.arange(T, device=idx.device).unsqueeze(0)
#         pos = self.pos_embed(pos_ids)
#         return tok + pos


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.tril(torch.ones(T, T, device=x.device)).bool()
        att = att.masked_fill(~mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        out = att @ v

        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * hidden_mult),
            nn.GELU(),
            nn.Linear(dim * hidden_mult, dim),
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads)
        self.ff   = FeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# ---------------------------------------------------------
# GPT MODEL (USING YOUR EMBEDDING)
# ---------------------------------------------------------
class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_seq_len=256,
        embed_dim=256,
        n_layers=6,
        n_heads=8,
    ):
        super().__init__()

        self.embedding = CharEmbedding(vocab_size, embed_dim, max_seq_len)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads) for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)

        # language modeling head
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        x = self.embedding(idx)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        if targets is None:
            return logits
        
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1)
        )
        return loss, logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -256:]

            logits = self.forward(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)

        return idx


# ---------------------------------------------------------
# GPU CHECK
# ---------------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = 120  # your char vocab size here
    model = GPT(vocab).to(device)

    x = torch.randint(0, vocab, (4, 128), device=device)
    y = torch.randint(0, vocab, (4, 128), device=device)

    loss, _ = model(x, targets=y)
    print("Loss:", loss.item())
