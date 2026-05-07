# PyTorch Operations Reference

## Modules (`torch.nn`)

### Layers

| Module | Signature | What it does |
|---|---|---|
| `nn.Embedding` | `(num_embeddings, embedding_dim)` | Lookup table mapping integer indices to dense vectors. Input: `(batch, seq_len)` of ints. Output: `(batch, seq_len, embedding_dim)`. |
| `nn.Linear` | `(in_features, out_features, bias=True)` | Learned affine transform: `x @ W.T + b`. Input: `(..., in_features)`. Output: `(..., out_features)`. |
| `nn.LayerNorm` | `(normalized_shape)` | Normalizes the last dimension to zero mean / unit variance, then applies learned scale (γ) and shift (β). |
| `nn.Dropout` | `(p)` | Randomly zeroes elements with probability `p` during training. No-op during eval. |
| `nn.GELU` | `()` | Gaussian Error Linear Unit activation. Smooth approximation of ReLU. |

### Containers

| Module | What it does |
|---|---|
| `nn.Module` | Base class for all models. Subclass it, define layers in `__init__`, wire them in `forward()`. |
| `nn.ModuleList` | Holds a list of submodules. Like a Python list but registers parameters properly. |

### Loss

| Module | What it does |
|---|---|
| `nn.CrossEntropyLoss` | Takes raw logits `(batch, vocab_size)` and integer targets `(batch,)`. Applies softmax internally, returns scalar loss. |

## Functional (`torch.nn.functional as F`)

| Function | What it does |
|---|---|
| `F.softmax(x, dim)` | Normalizes values along `dim` to a probability distribution (sum to 1). |
| `F.gelu(x)` | Functional version of GELU. Same thing, not a module. |
| `F.dropout(x, p, training)` | Functional version of Dropout. Must pass `training` flag manually. |

## Tensor Operations (`torch`)

### Creation

| Function | What it does |
|---|---|
| `torch.zeros(shape)` | Tensor of all zeros. |
| `torch.ones(shape)` | Tensor of all ones. |
| `torch.arange(n)` | Tensor `[0, 1, 2, ..., n-1]`. |
| `torch.triu(tensor, diagonal=1)` | Upper triangular — zeroes everything on and below the given diagonal. Useful for causal masks. |
| `torch.full(shape, value)` | Tensor filled with a constant. `torch.full((256, 256), float('-inf'))` for mask fill values. |

### Math

| Operation | What it does |
|---|---|
| `@` / `torch.matmul` | Matrix multiplication. Broadcasts over batch dimensions. |
| `tensor.transpose(dim0, dim1)` | Swaps two dimensions. |
| `tensor.view(shape)` / `tensor.reshape(shape)` | Reinterprets tensor as a different shape (same data). `-1` infers one dimension. |
| `tensor.contiguous()` | Ensures tensor memory layout is contiguous. Sometimes needed before `view()` after `transpose()`. |
| `tensor.masked_fill(mask, value)` | Fills positions where `mask` is `True` with `value`. Used to apply causal mask with `-inf`. |
| `tensor.mean()` | Mean of elements. Optionally along a `dim`. |

### Device

| Operation | What it does |
|---|---|
| `torch.device("mps")` | Apple Silicon GPU device. |
| `tensor.to(device)` | Moves tensor to a device. |
| `model.to(device)` | Moves all model parameters to a device. |

## Optimizer (`torch.optim`)

| Class | What it does |
|---|---|
| `optim.AdamW(params, lr, weight_decay)` | Adam with decoupled weight decay. Standard for transformer training. |
| `optimizer.zero_grad()` | Resets all parameter gradients to zero before a new backward pass. |
| `optimizer.step()` | Updates parameters using computed gradients. |

## Learning Rate Scheduler (`torch.optim.lr_scheduler`)

| Class | What it does |
|---|---|
| `CosineAnnealingLR(optimizer, T_max)` | Decays LR from initial value to ~0 following a cosine curve over `T_max` steps. |

## Autograd

| Operation | What it does |
|---|---|
| `loss.backward()` | Computes gradients of `loss` with respect to all parameters with `requires_grad=True`. |
| `torch.no_grad()` | Context manager that disables gradient tracking. Use during inference/generation. |

## Model State

| Operation | What it does |
|---|---|
| `model.train()` | Sets model to training mode (dropout active). |
| `model.eval()` | Sets model to eval mode (dropout disabled). |
| `model.parameters()` | Iterator over all learnable parameters. Pass to optimizer. |

## Data

| Class | What it does |
|---|---|
| `torch.utils.data.Dataset` | Base class. Subclass it, implement `__len__` and `__getitem__`. |
| `torch.utils.data.DataLoader` | Wraps a Dataset. Handles batching, shuffling, and feeding data to training loop. |
