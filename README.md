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

## Usage
Run the demo:
```bash
python scripts/run_demo.py
```

Run the full study (takes time due to multiple seeds):
```bash
python scripts/run_study.py
```
