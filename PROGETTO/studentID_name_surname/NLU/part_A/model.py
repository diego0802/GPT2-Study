import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    """Compute attention between tokens, allowing each token to gather context from others."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0 # Ensure divisibility
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads # Dimension per head

        # Projection layers for Q, K, V
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        """Forward pass of multi-head attention."""

        B, L, d_model = x.size() # Batch size, sequence length, embedding dim

        # Project input to Q, K, V
        q = self.w_q(x) # (B, L, d_model)
        k = self.w_k(x) # (B, L, d_model)
        v = self.w_v(x) # (B, L, d_model)

        # Reshape for multi-head attention: (B, n_heads, L, h_dim)
        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        # Compute scaled dot-product attention scores
        # (B, n_heads, L, h_dim) @ (B, n_heads, h_dim, L) -> (B, n_heads, L, L)
        similarity = q @ k.transpose(-2, -1) 

        # Scale by sqrt(h_dim)
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim)))

        # Apply causal mask (prevent attending to future tokens)
        similarity = similarity.masked_fill(mask == 0, float('-inf'))

        # Softmax to get attention weights
        attn = F.softmax(similarity, dim=-1)

        # Apply attention weights to values
        y = attn @ v  # (B, n_heads, L, h_dim)

        # Merge heads: transpose and reshape
        y = y.transpose(1, 2) # (B, L, n_heads, h_dim)
        # Concatenate outputs of each head (contiguous is necessary to use view())
        y = y.contiguous().view(B, L, d_model) # (B, L, d_model)

        # Output projection
        y = self.out_proj(y)

        return y

class FeedForward(nn.Module):
    """Feed-Forward Network: processes each token independently."""

    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            # Expand: d_model -> hidden_dim (increase capacity)
            nn.Linear(d_model, hidden_dim),
            # Non-linear activation
            nn.GELU(),
            # Compress: hidden_dim -> d_model (maintain shape for residual)
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        """Apply feed-forward transformation to each token independently."""
        return self.net(x)

class TransformerBlock(nn.Module):
    """Transformer block: attention + feed-forward with residual connections."""

    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model) # Normalize before attention
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model) # Normalize before feed-forward
        self.ff = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x, mask):
        """Process tokens: attention (gather context) then feed-forward (transform)."""

        # Layer norm → Attention → Residual connection
        x = x + self.attn(self.ln1(x), mask)
        # Layer norm → Feed-Forward → Residual connection
        x = x + self.ff(self.ln2(x))
        return x

class GPT2(nn.Module):
    """GPT2 model for joint intent classification and slot filling."""

    def __init__(
        self,
        vocab_size, 
        slots_size, 
        n_intents, 
        # GPT2 default hyperparameters
        pos_emb_size=1024,
        d_model=768,
        n_heads=12,
        num_layers=12,
        ff_dim=3072,
        dropout=0.1,
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size

        # Token embeddings: map vocabulary words to dense vectors
        self.token_embed = nn.Embedding(vocab_size, d_model)
        # Positional embeddings: encode token position information
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)

        # Stack of transformer blocks (attention + feed-forward)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer normalization
        self.ln_f = nn.LayerNorm(d_model)

        # Dropout before output layers
        self.dropout_final = nn.Dropout(dropout)

        # Slot outputs (sequence labeling): one slot label for each input token
        self.slot_out = nn.Linear(d_model, slots_size)
        # Intent output (sequence classification): classify the intent of the input sequence
        self.intent_out = nn.Linear(d_model, n_intents)

        # Causal mask: token i can only attend to tokens j where j <= i
        # (autoregressive: no attending to future tokens)
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        # Register as buffer (moved with .to(device), not a learnable parameter)
        self.register_buffer("mask", mask)
    
    def forward(self, idx, seq_lens):
        """Forward pass: return slot logits and intent logits."""

        B, L = idx.shape # batch size, sequence length

        # Sequence length must not exceed max positional embedding size
        assert L <= self.pos_emb_size

        # Token + positional embeddings
        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)

        # Slice causal mask to current sequence length
        mask = self.mask[:, :, :L, :L]

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final normalization + dropout before output heads
        x = self.ln_f(x)
        x = self.dropout_final(x)

        # Slot prediction: one slot label per token
        # (Note: we also predict a slot for CLS, but it will be ignored
        #  in loss calculation because ground truth has pad token there)
        slots = self.slot_out(x)

        # Intent prediction: use the CLS token (last token of sequence)
        tmp = []
        # For each sequence in batch, extract the CLS token vector
        for i in range(x.shape[0]):
            tmp.append(x[i, seq_lens[i]-1]) # -1: CLS is last token (0-indexed)
        cls_tokens = torch.stack(tmp)

        # Intent logits from CLS token
        intent = self.intent_out(cls_tokens)

        return slots, intent # ((B, L, slot_size), (B, n_intents)