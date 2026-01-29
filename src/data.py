import pandas as pd
import numpy as np
from datasets import load_dataset
from typing import Tuple, List

N_SAMPLES = 500
N_DISTRACTORS = 1000

# Global cache for dataframes to avoid reloading dataset multiple times
_DATA_CACHE = {}

def load_sst2_balanced(n_samples: int = 500, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      sample_df: DataFrame with N rows (balanced pos/neg), columns ['text','label'].
      rest_df:   Remaining examples to sample distractors from.
    """
    if "sst2_dev" not in _DATA_CACHE:
        _DATA_CACHE["sst2_dev"] = load_dataset("glue", "sst2")["validation"]
    
    ds = _DATA_CACHE["sst2_dev"]
    df = pd.DataFrame({"text": ds["sentence"], "label": ds["label"]})
    rng = np.random.default_rng(seed)

    # pick indices by label from original df index space (to keep 'rest' exact)
    idxs = []
    for label in [0, 1]:
        pool_idx = df.index[df.label == label].to_numpy()
        take = n_samples // 2
        choose_idx = rng.choice(pool_idx, size=take, replace=False)
        idxs.extend(list(choose_idx))

    idxs = np.array(sorted(idxs))
    sample_df = df.loc[idxs].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    rest_df = df.drop(index=idxs).reset_index(drop=True)
    return sample_df, rest_df

def get_distractors(n_needed: int, seed: int, rest_df: pd.DataFrame, avoid: set[str] | None = None) -> List[str]:
    """
    Return n_needed distractor texts.
    Priority: rest_df (dev leftovers) -> SST-2 train split -> sample-with-replacement if still short.
    `avoid` is a set of texts to exclude (e.g., your clean set).
    """
    if "sst2_train" not in _DATA_CACHE:
        _DATA_CACHE["sst2_train"] = pd.DataFrame({
            "text": load_dataset("glue", "sst2")["train"]["sentence"]
        })
    train_df = _DATA_CACHE["sst2_train"]

    if avoid is None:
        avoid = set()
    rng = np.random.default_rng(seed)

    base_pool = [t for t in rest_df["text"].tolist() if t not in avoid]
    out = []

    if base_pool:
        take = min(n_needed, len(base_pool))
        idx = rng.choice(len(base_pool), size=take, replace=False)
        out.extend([base_pool[i] for i in idx])

    short = n_needed - len(out)
    if short > 0:
        extra_pool = [t for t in train_df["text"].tolist() if t not in avoid and t not in out]
        if len(extra_pool) >= short:
            idx = rng.choice(len(extra_pool), size=short, replace=False)
            out.extend([extra_pool[i] for i in idx])
        else:
            # Last resort: sample with replacement from whatever we have
            pool = extra_pool if len(extra_pool) > 0 else base_pool
            idx = rng.choice(len(pool), size=short, replace=True)
            out.extend([pool[i] for i in idx])

    return out[:n_needed]
