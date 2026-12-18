import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        # Call the parent class's __init__ (nn.Module)
        # This sets up PyTorch module functionality (parameters, gradients, etc.)
        super().__init__()

        # Verify that d_model is divisible by n_heads
        assert d_model % n_heads == 0

        # Store number of attention heads as an instance attribute
        self.n_heads = n_heads

        # Calculate dimension per head
        self.h_dim = d_model // n_heads

        # Create Linear layers for Query, Key, Value projections
        # These learn to transform input into Q, K, V matrices
        # Each is a neural network layer: input and output shape (d_model, d_model)
        self.w_q = nn.Linear(d_model, d_model) # Query
        self.w_k = nn.Linear(d_model, d_model) # Key
        self.w_v = nn.Linear(d_model, d_model) # Value

        # Output projection layer: combines multi-head outputs back to d_model
        self.out_proj = nn.Linear(d_model, d_model)

        # Dropout layers required by the exercise:
        # 1. dropout_attn: Applied AFTER attention weights (softmax) are computed
        #    → Regularizes the attention distribution, prevents over-reliance on specific tokens
        # 2. dropout_out: Applied AFTER the output projection (out_proj) in MultiHeadAttention
        #    → Regularizes the transformed representation before passing to next layer
        self.dropout_attn = nn.Dropout(dropout)   # After softmax
        self.dropout_out = nn.Dropout(dropout)   # After out_proj

    def forward(self, x, mask):
        """
        Forward pass of Multi-Head Attention.
        
        Args:
            x: Input tensor of shape (B, L, d_model)
            - B: Batch size (number of sequences)
            - L: Sequence length (number of tokens per sequence)
            - d_model: Embedding dimension
            mask: Causal mask of shape (B, 1, L, L) or (1, 1, L, L)
                - 1: token can attend to previous tokens
                - 0: token cannot attend (masked with -inf)
        
        Returns:
            y: Output tensor of shape (B, L, d_model)
            - Same shape as input, but each token now contains
                information from other tokens via attention
        """
        B, L, d_model = x.size()

        # Project input to queries, keys, and values
        # Reshape to (B, n_heads, L, h_dim) and transpose for multi-head
        q = self.w_q(x).view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        k = self.w_k(x).view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = self.w_v(x).view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        # Compute scaled dot-product attention scores
        similarity = (q @ k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.h_dim))
        similarity = similarity.masked_fill(mask == 0, float('-inf'))

        # Apply softmax to get attention weights
        attn = F.softmax(similarity, dim=-1)

        # Apply dropout after Softmax
        attn = self.dropout_attn(attn)

        # Apply attention weights to values
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, L, d_model)
        y = self.out_proj(y)

        # Apply dropout after out_proj
        y = self.dropout_out(y)          

        return y
    
class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(

            # EXPANSION: Increase dimensionality (d_model → hidden_dim)
            # - Typically 4x d_model for more capacity
            nn.Linear(d_model, hidden_dim),

            # ACTIVATION: GELU (Gaussian Error Linear Unit)
            # - Smooth non-linearity, better than ReLU for transformers
            nn.GELU(),

            # COMPRESSION: Back to original dimension (hidden_dim → d_model)
            # - Required for residual connection (x + FFN(x))
            nn.Linear(hidden_dim, d_model),

            # REGULARIZATION: Dropout to prevent overfitting
            # - Applied after all transformations
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Applied over each token independently
        return self.net(x)
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()

        # LayerNorm before attention: normalizes each token's features
        self.ln1 = nn.LayerNorm(d_model)
        
        # Multi-Head Attention: tokens attend to each other
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)

        # LayerNorm before feed-forward: normalizes again
        self.ln2 = nn.LayerNorm(d_model)

        # Feed-Forward: processes each token independently
        self.ff = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x, mask):
        # Pre-norm transformer block:
        # 1. Normalize → Attention → Residual connection
        x = x + self.attn(self.ln1(x), mask)
        # 2. Normalize → Feed-Forward → Residual connection
        x = x + self.ff(self.ln2(x))
        return x
    
class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size,
        pos_emb_size=1024,
        d_model=768,
        n_heads=12,
        num_layers=12,
        ff_dim=3072,
        dropout=0.1,
        weight_tying=False
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size
        self.weight_tying = weight_tying

        # Embeddings: token + positional
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.dropout_emb = nn.Dropout(dropout) # Dropout after embeddings
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)

        # Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output layer (with optional weight tying)
        if weight_tying:
            # Share weights between input embeddings and output layer
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.token_embed.weight
        else:
            self.lm_head = nn.Linear(d_model, vocab_size)

        # Causal mask (lower triangular) for autoregressive generation
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)
    
    def forward(self, idx):
        B, L = idx.shape
        assert L <= self.pos_emb_size

        # Token + positional embeddings + dropout
        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)
        x = self.dropout_emb(x)

        if hasattr(self, 'dropout_emb'):
            x = self.dropout_emb(x)

        # Causal mask: prevents attending to future tokens
        mask = self.mask[:, :, :L, :L]

        # Transformer blocks: attention + feed-forward
        for block in self.blocks:
            x = block(x, mask)

        # Final layer norm + output projection
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits
