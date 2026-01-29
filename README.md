# CharLM Project

This project evaluates character-aware models (CANINE) against subword models (RoBERTa, SBERT) under typo attacks.

## Structure
- `src/`: contains the core modules.
    - `attacks.py`: Logic for generating keyboard typos and random substitutions.
    - `data.py`: Loads SST-2 dataset and handles distractor sampling.
    - `metrics.py`: Implements Cosine Similarity, Top-K, and Bootstrap CI.
    - `models.py`: Wrappers for Hugging Face and SentenceTransformer models.
    - `visualization.py`: Tools for side-by-side tokenization and diff views.
- `scripts/`:
    - `run_study.py`: Runs the full evaluation and saves results to `robust_eval_outputs/`.
    - `run_demo.py`: Runs a visual demo of tokenization and retrieval.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```


## Results

The following plots demonstrate the robustness of Character-Aware models (CANINE) compared to Subword models (RoBERTa, SBERT) under various typo attacks.

### Retrieval Accuracy (R@1)
![Retrieval Accuracy](plots/r1_by_attack.png)
*Figure 1: Top-1 Retrieval Accuracy across different attack types and intensities.*

### Cosine Similarity Stability
![Cosine Similarity](plots/cosine_by_attack.png)
*Figure 2: Pairwise Cosine Similarity between clean and attacked text embeddings.*

## Usage
Run the demo:
```bash
python scripts/run_demo.py
```

Run the full study (takes time due to multiple seeds):
```bash
python scripts/run_study.py
```
