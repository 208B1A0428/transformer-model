import torch
import torch.nn as nn

class CharEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size):
        super().__init__()
        
        # 1) Character embedding table
        self.token_embed = nn.Embedding(vocab_size, embed_dim)

        # 2) Positional embedding table
        self.pos_embed = nn.Embedding(block_size, embed_dim)

        # 3) store block_size to create position ids
        self.block_size = block_size

    def forward(self, x):
        """
        x shape: (batch_size, seq_len)
        returns: (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len = x.size()

        # Create position ids: [0,1,2,3,...seq_len]
        positions = torch.arange(seq_len, device=x.device)
        positions = positions.unsqueeze(0)          # (1, seq_len)
                                                    # broadcast → (batch, seq_len)

        tok_emb = self.token_embed(x)               # (B, seq, embed_dim)
        pos_emb = self.pos_embed(positions)         # (B, seq, embed_dim)

        return tok_emb + pos_emb                    # final embeddings
