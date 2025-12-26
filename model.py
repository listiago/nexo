import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ========= MULTI-HEAD SELF-ATTENTION COM CAUSAL MASK =========
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        """
        x: (B, T, C)
        """
        B, T, C = x.shape

        # Linear projections and reshape
        K = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        Q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        V = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)

        # -------- ATTENTION SCORES --------
        scores = Q @ K.transpose(-2, -1) / self.scale  # (B, H, T, T)

        # -------- CAUSAL MASK --------
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # -------- SOFTMAX --------
        weights = torch.softmax(scores, dim=-1)  # (B, H, T, T)

        # -------- OUTPUT --------
        out = weights @ V  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.out(out)

        return out


# ========= FEEDFORWARD (MLP) =========
class FeedForward(nn.Module):
    def __init__(self, embed_dim, ff_dim):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


# ========= TRANSFORMER BLOCK =========
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.ff = FeedForward(embed_dim, ff_dim)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # Multi-head attention with residual connection
        attn_out = self.attn(x)
        x = x + attn_out  # Residual connection
        x = self.ln1(x)

        # Feedforward with residual connection
        ff_out = self.ff(x)
        x = x + ff_out  # Residual connection
        x = self.ln2(x)

        return x


# ========= IMPROVED GPT (PASSO 5) =========
class ImprovedGPT(nn.Module):
    def __init__(self, vocab_size, context_size=256, embed_dim=128, num_heads=8, num_layers=6, ff_dim=None):
        super().__init__()

        if ff_dim is None:
            ff_dim = 4 * embed_dim  # Standard GPT ratio

        self.context_size = context_size
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(context_size, embed_dim)

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim) for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x, return_attention=False):
        """
        x: (B, T)
        """
        B, T = x.shape

        positions = torch.arange(0, T, device=x.device)
        pos_emb = self.pos_emb(positions)

        tok_emb = self.token_emb(x)

        h = tok_emb + pos_emb

        # Pass through all transformer blocks
        for block in self.blocks:
            h = block(h)

        h = self.ln_f(h)
        logits = self.fc(h)

        if return_attention:
            return logits, None  # Placeholder for attention weights
        return logits
