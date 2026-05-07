# Mini LLM — Architecture Reference

## External Dependencies

| What | Name | Purpose |
|---|---|---|
| Dataset | TinyStories (HuggingFace) | Training corpus |
| Tokenizer | GPT-2 BPE (HuggingFace `transformers`) | Text → token IDs |
| Framework | PyTorch (MPS backend) | Training on Apple Silicon |

## Architecture Parameters

| Parameter | Value |
|---|---|
| d_model | 384 |
| n_heads | 6 |
| n_layers | 6 |
| d_ff (FFN hidden) | 1536 (4 × d_model) |
| vocab_size | ~32K (from GPT-2 tokenizer) |
| context_length | 256 |
| dropout | 0.1 |
| positional encoding | Learned (256, 384) embedding table |
| batch_size | 8–16 |
| learning_rate | 3e-4 with cosine decay |
| weight_tying | yes (share embedding + output projection) |

Estimated ~40M parameters.

## Trained Parameters Per Layer

### Attention Block
| Matrix | Shape | Notes |
|---|---|---|
| W_Q | (384, 384) | Query projection |
| W_K | (384, 384) | Key projection |
| W_V | (384, 384) | Value projection |
| W_O | (384, 384) | Output projection (recombines heads) |
| LayerNorm γ, β | (384) each | Pre-attention normalization |

### Feed-Forward Block
| Matrix | Shape | Notes |
|---|---|---|
| W_1, b_1 | (384, 1536) | Expand |
| W_2, b_2 | (1536, 384) | Compress back |
| LayerNorm γ, β | (384) each | Pre-FFN normalization |

× 6 layers

### Global (not per-layer)
| Matrix | Shape | Notes |
|---|---|---|
| Token embedding | (32K, 384) | Lookup table: token ID → vector |
| Position embedding | (256, 384) | Lookup table: position → vector |
| Output projection | (384, 32K) | Weight-tied with token embedding |
| Final LayerNorm γ, β | (384) each | Before output projection |

### NOT trained (computed)
| Component | Notes |
|---|---|
| Attention scores | QK^T / √d — computed, not stored |
| Softmax | Activation function, no parameters |

## Stretch Goal: RoPE Positional Encoding
| Component | Notes |
|---|---|
| RoPE | Deterministic rotation from sine/cosine — replaces learned position embedding table, no parameters |
