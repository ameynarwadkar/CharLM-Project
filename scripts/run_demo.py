import os
import sys
import torch
import numpy as np
from transformers import AutoTokenizer

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src import attacks, visualization, models, metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

EXAMPLES = [
    "The plot was surprisingly moving and the acting was superb.",
    "I wouldn't recommend this product to anyone.",
    "Service was quick but the food was bland."
]

def run_tokenization_demo():
    print("\n=== TOKENIZATION & CHAR DIFF DEMO ===")
    variants = attacks.make_variants(EXAMPLES)
    kbd_easy = variants["kbd_easy"]
    
    # Load tokenizers for visualization
    tok_roberta = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)
    tok_canine = AutoTokenizer.from_pretrained("google/canine-c", use_fast=True)

    for clean, atk in zip(EXAMPLES, kbd_easy):
        visualization.show_tokens_side_by_side(clean, atk, tok_roberta, tok_canine)

def run_retrieval_demo(clean_list, attacked_list, n_distractors=100):
    # Initialize models
    sbert = models.make_model(models.MODEL_SPECS["sbert_miniLM"], DEVICE)
    canine = models.make_model(models.MODEL_SPECS["canine_c"], DEVICE)
    
    # Fake distractors for demo (using just repeated examples to simulate pool if needed, 
    # but ideally we'd load real ones. For simplicity here, we'll skip external data dep 
    # if not critically needed, OR import data module)
    from src import data
    _, rest_df = data.load_sst2_balanced(n_samples=10, seed=42) # small load
    distractors = data.get_distractors(n_distractors, seed=777, rest_df=rest_df, avoid=set(clean_list + attacked_list))

    cand_texts = attacked_list + distractors

    print(f"\n=== RETRIEVAL (top-5) [Pool size: {len(cand_texts)}] ===")
    
    # Encode
    clean_sbert = sbert.encode(clean_list)
    cand_sbert = sbert.encode(cand_texts)
    
    clean_can = canine.encode(clean_list)
    cand_can = canine.encode(cand_texts)

    for i, q in enumerate(clean_list):
        # SBERT
        sims_sbert = metrics.cosine_sim_matrix(clean_sbert[i:i+1], cand_sbert)[0]
        # CANINE
        sims_can = metrics.cosine_sim_matrix(clean_can[i:i+1], cand_can)[0]

        def get_topk(sims, k=5):
            idx = np.argsort(-sims)[:k]
            return [(j, sims[j]) for j in idx]

        print(f"\nQuery: {q}")
        
        print("SBERT Top-5:")
        for idx, score in get_topk(sims_sbert):
            mark = "✓" if idx == i else " "
            print(f" {mark} {score:.3f} | {cand_texts[idx][:60]}...")

        print("CANINE Top-5:")
        for idx, score in get_topk(sims_can):
            mark = "✓" if idx == i else " "
            print(f" {mark} {score:.3f} | {cand_texts[idx][:60]}...")

def main():
    run_tokenization_demo()
    
    variants = attacks.make_variants(EXAMPLES)
    print("\n>>> RETRIEVAL on KBD-EASY")
    run_retrieval_demo(EXAMPLES, variants["kbd_easy"])

if __name__ == "__main__":
    main()
