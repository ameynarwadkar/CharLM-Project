import os
import sys
import collections
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add the project root to the path so we can import src
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src import utils, models, data, attacks, metrics

# Config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [123, 456, 789]
N_SAMPLES = 500
N_DISTRACTORS = 1000

def run_once(seed: int) -> list[dict]:
    # 1. Load Data
    sample_df, rest_df = data.load_sst2_balanced(N_SAMPLES, seed=seed)
    clean_texts = sample_df["text"].tolist()
    distractor_texts = data.get_distractors(N_DISTRACTORS, seed=seed, rest_df=rest_df, avoid=set(clean_texts))

    rows = []
    # 2. Iterate Models
    for model_key in models.MODEL_SPECS.keys():
        print(f"Processing {model_key} (seed={seed})...")
        clean_emb = models.embed_texts_cached(model_key, tuple(clean_texts), DEVICE)
        dist_emb  = models.embed_texts_cached(model_key, tuple(distractor_texts), DEVICE)

        # 3. Iterate Attacks
        for attack_name, attack_cfg in attacks.ATTACKS.items():
            # Attack with mixed seed
            attacked_texts = attacks.apply_attack(clean_texts, attack_cfg, seed=seed * 31 + 7)
            attacked_emb   = models.embed_texts_cached(model_key, tuple(attacked_texts), DEVICE)

            # Pairwise cosine
            num = np.sum(clean_emb * attacked_emb, axis=1)
            den = (np.linalg.norm(clean_emb, axis=1) * np.linalg.norm(attacked_emb, axis=1)) + 1e-12
            pair_cos = (num / den).astype(np.float64)

            # Retrieval
            cand_emb = np.vstack([attacked_emb, dist_emb])
            sim_mat = metrics.cosine_sim_matrix(clean_emb, cand_emb)

            r1_mean, r1_vec = metrics.retrieval_topk_acc(sim_mat, k=1, attacked_count=len(attacked_emb))
            r5_mean, r5_vec = metrics.retrieval_topk_acc(sim_mat, k=5, attacked_count=len(attacked_emb))

            rows.append({
                "model": model_key,
                "attack": attack_name,
                "seed": seed,
                "pair_cos_vec": pair_cos,
                "r1_vec": r1_vec,
                "r5_vec": r5_vec,
                "N_queries": len(clean_texts),
                "pool_size": len(attacked_texts) + len(distractor_texts),
                "typo_rate": attack_cfg["rate"],
                "attack_type": attack_cfg["type"],
            })
    return rows

def aggregate_runs(all_runs: list[dict]) -> pd.DataFrame:
    key_to_runs = collections.defaultdict(list)
    for r in all_runs:
        key_to_runs[(r["model"], r["attack"])].append(r)

    agg_rows = []
    for (model, attack), run_list in key_to_runs.items():
        cos_vec = np.concatenate([r["pair_cos_vec"] for r in run_list], axis=0)
        r1_vec  = np.concatenate([r["r1_vec"] for r in run_list], axis=0)
        r5_vec  = np.concatenate([r["r5_vec"] for r in run_list], axis=0)

        cos_mean, cos_lo, cos_hi = metrics.bootstrap_ci(cos_vec, seed=2025)
        r1_mean,  r1_lo,  r1_hi  = metrics.bootstrap_ci(r1_vec, seed=2025)
        r5_mean,  r5_lo,  r5_hi  = metrics.bootstrap_ci(r5_vec, seed=2025)

        meta = run_list[0]
        agg_rows.append({
            "model": model,
            "attack": attack,
            "attack_type": meta["attack_type"],
            "typo_rate": meta["typo_rate"],
            "seeds": len(run_list),
            "pair_cosine_mean": round(cos_mean, 4),
            "pair_cosine_CI95": f"[{cos_lo:.4f}, {cos_hi:.4f}]",
            "R@1_mean": round(r1_mean, 4),
            "R@1_CI95": f"[{r1_lo:.4f}, {r1_hi:.4f}]",
            "R@5_mean": round(r5_mean, 4),
            "R@5_CI95": f"[{r5_lo:.4f}, {r5_hi:.4f}]",
        })
    df = pd.DataFrame(agg_rows).sort_values(["model", "attack"]).reset_index(drop=True)
    return df

def main():
    utils.log_versions(DEVICE)
    os.makedirs("robust_eval_outputs", exist_ok=True)
    
    all_runs = []
    for s in SEEDS:
        print(f"\n=== Running Seed {s} ===")
        all_runs.extend(run_once(s))

    results_df = aggregate_runs(all_runs)
    print("\n=== Aggregated Results ===")
    print(results_df.to_string())

    out_csv = os.path.join("robust_eval_outputs", "results_sst2_char_noise.csv")
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")

if __name__ == "__main__":
    main()
