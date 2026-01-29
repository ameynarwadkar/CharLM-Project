import torch
import torch.nn as nn
import transformers
import datasets
import sentence_transformers
import scipy

def log_versions(device):
    print(f"torch={torch.__version__}  transformers={transformers.__version__}  "
          f"datasets={datasets.__version__}  sentence-transformers={sentence_transformers.__version__}  "
          f"scipy={scipy.__version__}")
    print("DEVICE:", device)

def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pool over valid tokens (per attention mask)."""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B, T, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                  # (B, H)
    denom = mask.sum(dim=1).clamp(min=1e-9)                         # (B, 1)
    return summed / denom
