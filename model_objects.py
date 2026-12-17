import torch.nn as nn
import torch
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

        
class FeedForward(nn.Module):
    def __init__(self, cfg, ffn_bias:bool=False):
        super().__init__()

        # Calculate hidden dim once and cast to integer
        hidden_dim = int(8 * cfg["emb_dim"] / 3)

        self.w_gate = nn.Linear(cfg["emb_dim"], hidden_dim, bias = ffn_bias)
        self.w_up = nn.Linear(cfg["emb_dim"], hidden_dim, bias = ffn_bias)
        self.w_down = nn.Linear(hidden_dim, cfg["emb_dim"], bias = ffn_bias)
        self.w_down.is_residual_proj = True  # Tag for residual scaling

    def forward(self, x):
        x_gate = self.w_gate(x)
        x_gate_swish = nn.functional.silu(x_gate)           # SiLU does z/(1+e^(-z)) or z*sigmoid(z); SiLU stands for Sigmoid Linear Unit
        x_up = self.w_up(x)

        # The standard * operator does the same thing that torch.mul does
        return self.w_down(torch.mul(x_gate_swish, x_up))


def rotate_half(x):
    # Splitting into two tensors along the last dimension
    x1, x2 = x.chunk(2, dim=-1)

    # Negating the second half and putting it in front of the first half
    return torch.cat([-x2, x1], dim=-1)


# Details in Ch 3 - 4_Multi...ipynb and Ch 3 - 3_Causal...ipynb
# view, transpose, shape, and stride
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out,
                context_length, dropout, num_heads, num_kv_heads=None, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        # num_kv_heads=None (the default) means "no GQA" -- keys/values get one head per query head, same as standard multi-head attention.
        # Pass a smaller num_kv_heads to enable GQA: query heads are grouped into num_kv_heads groups, each group sharing one K/V head.
        if num_kv_heads is None:
            num_kv_heads = num_heads
        assert num_heads % num_kv_heads == 0, \
            "num_heads must be divisible by num_kv_heads"
        
        self.d_out = d_out
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads   # how many query heads share each K/V head
        
        self.head_dim = d_out // num_heads          # Reduces the projection dim to match the desired output dim
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        # K/V project to num_kv_heads * head_dim instead of num_heads * head_dim -- this is the entire parameter/compute saving GQA provides. 
        # With num_kv_heads == num_heads (the default), this is identical in size to standard MHA's W_key/W_value.
        self.W_key = nn.Linear(d_in, num_kv_heads * self.head_dim, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, num_kv_heads * self.head_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)         # Uses a Linear layer to combine head outputs; bias=True is the default
        self.out_proj.is_residual_proj = True           # Tag for residual scaling
        self.dropout_p  = dropout                      # stored as a float, not nn.Dropout -- SDPA takes dropout_p directly
        # No causal mask buffer: F.scaled_dot_product_attention(..., is_causal=True) builds and applies the causal mask internally 
        # without ever materializing a (context_length, context_length) tensor, so there's nothing to register or slice here. 
        # This also means this class no longer needs context_length at all except for sizing the RoPE cache below.

        # Compute positions and dim indices for the MAXIMUM possible context length
        positions = torch.arange(context_length).float()
        dim_indices = torch.arange(0, self.head_dim, 2).float()     # Stepping by 2, as the dimensions are paired
    
        # Compute frequencies and the full outer-product matrix of angles
        frequencies = 10000.0 ** -(dim_indices / self.head_dim)          # Results in a vector of size head_dim // 2
        angles = torch.outer(positions, frequencies)        # Shape: [num_tokens, head_dim // 2]

        # Duplicating the angles so every feature pair shares the same angle
        # By concatenating the matrix to itself, we get a matrix of size: num_tokens x head_dim
        angles_full = torch.cat([angles, angles], dim=-1)
    
        # Calculating sine and cosine
        cos_cached = torch.cos(angles_full)
        sin_cached = torch.sin(angles_full)

        # Registering the below variables as buffers ensures that they're not trainable and they are moved to the GPU when model.to('cuda') is called
        self.register_buffer("cos_cached", cos_cached)
        self.register_buffer("sin_cached", sin_cached)

    
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)            # Tensor shape: [b, num_tokens, num_kv_heads * head_dim]
        queries = self.W_query(x)       # Tensor shape: [b, num_tokens, num_heads * head_dim]
        values = self.W_value(x)        ##$ Same as keys?
        
        keys = keys.view(b, num_tokens, self.num_kv_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_kv_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        ##$ The comment on the next line needs to be verified
        keys = keys.transpose(1, 2)     # Transposes from shape (b, num_tokens, num_heads, head_dim) to (b, num_kv_heads, num_tokens, head_dim)
        queries = queries.transpose(1, 2)           # (b, num_kv_heads, num_tokens, head_dim)
        values = values.transpose(1, 2)

        # Fetching the cosine and sine values
        cos = self.cos_cached[:num_tokens, :]       # Shape: [num_tokens, head_dim]
        sin = self.sin_cached[:num_tokens, :]       # Shape: [num_tokens, head_dim]

        # Apply the rotation (using the values cached in the register buffer makes the below calculation faster)
        # Broadcasts fine against either num_heads or num_kv_heads -- only head_dim and num_tokens need to match, which they do regardless of head count.
        queries = (queries * cos) + (rotate_half(queries) * sin)
        keys = (keys * cos) + (rotate_half(keys) * sin)

        # GQA: expand each K/V head to be shared by num_kv_groups query heads, so keys/values go from num_kv_heads back up to num_heads before SDPA.
        # With num_kv_heads == num_heads (no GQA), num_kv_groups == 1 and this is a no-op. repeat_interleave (not repeat) so head i's queries land
        # on the K/V head it's actually grouped with.
        if self.num_kv_groups > 1:
            keys = keys.repeat_interleave(self.num_kv_groups, dim=1)
            values = values.repeat_interleave(self.num_kv_groups, dim=1)
        
        # F.scaled_dot_product_attention dispatches to a fused kernel (Flash Attention on supported GPUs, e.g. L4/Ada) that computes the same
        # scaled-dot-product-attention-with-causal-mask math as the manual version below did, but without ever writing the full (num_tokens,
        # num_tokens) attention score/weight matrices to GPU memory. is_causal=True builds the causal mask internally -- no stored buffer needed.
        # dropout_p is only applied during training (SDPA doesn't auto-disable it in eval mode the way nn.Dropout does, so this has to be explicit).

        # Replaces manual attention matrix + masking + softmax with FlashAttention/SDPA (scaled dot-product attention)
        context_vec = F.scaled_dot_product_attention(
            queries, keys, values, 
            is_causal=True, 
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        
        # context_vec = (attn_weights @ values).transpose(1, 2)    # output dim: (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.transpose(1, 2)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )
        context_vec = self.out_proj(context_vec)         # Adds an optional linear projection
        
        return context_vec


# Details in Ch 4 - 4_Transf...ipynb
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            num_kv_heads=cfg.get("n_kv_heads"),   # None (default) = no GQA, same as before
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = nn.RMSNorm(cfg["emb_dim"])
        self.norm2 = nn.RMSNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)         # Output dims: (b, num_tokens, d_in)          Note that emd_dim = d_in = d_out
        x = self.att(x)           # Output dims: (b, num_tokens, d_out)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x                    # Output dims: (b, num_tokens, d_out)


# Details in Ch 4 - 4_Transf...ipynb and Ch 4 - 5_Gen...ipynb
# gradients and backprop
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        
        self.final_norm = nn.RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

        # Weight tying: nn.Embedding.weight is (vocab_size, emb_dim), and  nn.Linear(emb_dim, vocab_size).weight is 
        # (out_features, in_features) = (vocab_size, emb_dim) -- identical shape, so this assignment makes out_head.weight literally the 
        # same Parameter object as tok_emb.weight (not a copy). Gradients from both usages accumulate into that one tensor, and the optimizer
        # only ever sees it once. Saves ~vocab_size * emb_dim parameters (out_head's separately-initialized weight is discarded here in favor 
        # of tok_emb's). 
        self.out_head.weight = self.tok_emb.weight
        
    
    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape      # in_idx is a batch of input text
        tok_embeds = self.tok_emb(in_idx)       # PyTorch looks up the emb_dim vector for every single token in this batch
        
        x = tok_embeds
        x = self.drop_emb(x)
        # x = self.trf_blocks(x)           # Output dims: (b, num_tokens, d_out)
        
        # Pass each block through activation checkpointing during training (gradient checkpointing)
        for block in self.trf_blocks:
            if self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        
        x = self.final_norm(x)           # same dims as above
        logits = self.out_head(x)         # Output dims: (b, num_tokens, vocab_size)
        return logits
