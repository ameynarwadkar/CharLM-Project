import random
import string
from typing import List, Dict

# Keyboard adjacency (programmatic) for lowercase letters & digits
_QWERTY_ROWS = [
    list("1234567890"),
    list("qwertyuiop"),
    list("asdfghjkl"),
    list("zxcvbnm")
]

# Attacks: parameterized by fraction of characters modified
ATTACKS = {
    "rand_subst_easy": {"type": "rand_subst", "rate": 0.05},
    "rand_subst_hard": {"type": "rand_subst", "rate": 0.10},
    "kbd_typo_easy":   {"type": "kbd_typo",   "rate": 0.05},
    "kbd_typo_hard":   {"type": "kbd_typo",   "rate": 0.10},
    "double_subst":    {"type": "rand_subst", "rate": 0.15},
}

def build_kbd_neighbors() -> Dict[str, str]:
    neighbors = {}
    for r, row in enumerate(_QWERTY_ROWS):
        for c, ch in enumerate(row):
            neigh = set()
            # same row left/right
            if c - 1 >= 0: neigh.add(row[c-1])
            if c + 1 < len(row): neigh.add(row[c+1])
            # adjacent rows (rough adjacency)
            for dr in (-1, 1):
                rr = r + dr
                if 0 <= rr < len(_QWERTY_ROWS):
                    for dc in (-1, 0, 1):
                        cc = c + dc
                        if 0 <= cc < len(_QWERTY_ROWS[rr]):
                            neigh.add(_QWERTY_ROWS[rr][cc])
            # keep only alnum (we already have only alnum in rows)
            neigh.discard(ch)
            neighbors[ch] = "".join(sorted(neigh))
    return neighbors

KBD_NEIGHBORS = build_kbd_neighbors()

def kbd_neighbors(ch: str) -> str:
    return KBD_NEIGHBORS.get(ch.lower(), "")

def perturb_text(text: str, attack_type: str, rate: float, seed: int) -> str:
    """
    attack_type: 'rand_subst' or 'kbd_typo'
    rate: fraction of alphanumeric characters to modify
    seed: per-example seed (local RNG)
    """
    rng = random.Random(seed)
    if not text or rate <= 0.0:
        return text

    chars = list(text)
    idxs = [i for i, c in enumerate(chars) if c.isalnum()]
    if not idxs:
        return text

    n_edits = max(1, int(len(idxs) * rate))
    edit_positions = rng.sample(idxs, k=min(n_edits, len(idxs)))

    for pos in edit_positions:
        c = chars[pos]
        if attack_type == "rand_subst":
            pool = string.ascii_letters + string.digits
            repl = rng.choice(pool)
        elif attack_type == "kbd_typo":
            neigh = kbd_neighbors(c)
            if neigh:
                repl = rng.choice(neigh)
            else:
                pool = string.ascii_letters + string.digits
                repl = rng.choice(pool)
        else:
            raise ValueError(f"Unknown attack_type: {attack_type}")

        # preserve original case
        if c.isalpha():
            repl = repl.upper() if c.isupper() else repl.lower()
        chars[pos] = repl
    return "".join(chars)

def apply_attack(texts: List[str], attack_cfg: Dict, seed: int) -> List[str]:
    """Apply attack to a list of texts; vary seed per example for diversity."""
    return [perturb_text(t, attack_cfg["type"], attack_cfg["rate"], seed + i) for i, t in enumerate(texts)]

def make_variants(texts: List[str], seed_base: int = 123) -> Dict[str, List[str]]:
    return {
        "kbd_easy":  [perturb_text(t, attack_type="kbd_typo",  rate=0.08, seed=seed_base+i) for i, t in enumerate(texts)],
        "rand_hard": [perturb_text(t, attack_type="rand_subst", rate=0.15, seed=seed_base*31+i) for i, t in enumerate(texts)],
    }
