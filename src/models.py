import torch
from torch import nn
import numpy as np
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from functools import lru_cache
from .utils import masked_mean_pool

BATCH_SIZE = 64
MAX_LEN = 96

# Models: two sentence-embedding baselines + a character-level encoder (CANINE-C)
MODEL_SPECS = {
    "sbert_roberta": {"kind": "sbert",   "name": "sentence-transformers/all-distilroberta-v1"},
    "sbert_miniLM":  {"kind": "sbert",   "name": "sentence-transformers/all-MiniLM-L6-v2"},
    "canine_c":      {"kind": "encoder", "name": "google/canine-c"},  # pooled with masked-mean
    "canine_s":      {"kind": "encoder", "name": "google/canine-s"},  # pooled with mean
}

class EncoderWrapper(nn.Module):
    """Wraps HF encoder to produce sentence embeddings (masked mean pooling)."""
    def __init__(self, model_name: str, device: str):
        super().__init__()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = BATCH_SIZE, max_length: int = MAX_LEN) -> np.ndarray:
        out_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            toks = self.tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)
            out = self.model(**toks)
            pooled = masked_mean_pool(out.last_hidden_state, toks["attention_mask"])
            out_vecs.append(pooled.detach().cpu())
        return torch.vstack(out_vecs).numpy()

class SBERTWrapper:
    """SentenceTransformer models already output sentence embeddings."""
    def __init__(self, model_name: str, device: str):
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True
        )

def make_model(spec: Dict, device: str) -> object:
    if spec["kind"] == "sbert":
        return SBERTWrapper(spec["name"], device)
    elif spec["kind"] == "encoder":
        return EncoderWrapper(spec["name"], device)
    else:
        raise ValueError(f"Unknown model kind: {spec['kind']}")

# Keep model instances alive (avoid repeated re-loading)
_MODEL_INSTANCES: Dict[str, object] = {}

def get_model_instance(model_key: str, device: str):
    if model_key not in _MODEL_INSTANCES:
        _MODEL_INSTANCES[model_key] = make_model(MODEL_SPECS[model_key], device)
    return _MODEL_INSTANCES[model_key]

@lru_cache(maxsize=None)
def embed_texts_cached(model_key: str, texts_tuple: Tuple[str, ...], device: str) -> np.ndarray:
    """Cache embeddings for (model, texts) pairs to avoid recomputation."""
    model = get_model_instance(model_key, device)
    texts = list(texts_tuple)
    if isinstance(model, SBERTWrapper):
        return model.encode(texts, batch_size=BATCH_SIZE)
    else:
        return model.encode(texts, batch_size=BATCH_SIZE, max_length=MAX_LEN)
