import textwrap

def mark_char_diffs(a: str, b: str) -> str:
    """
    Returns two lines:
      a_marked
      b_marked
    with changed characters wrapped in [ ] to highlight edits.
    """
    out_a, out_b = [], []
    L = max(len(a), len(b))
    for i in range(L):
        ca = a[i] if i < len(a) else ""
        cb = b[i] if i < len(b) else ""
        if ca == cb:
            out_a.append(ca)
            out_b.append(cb)
        else:
            out_a.append(f"[{ca}]")
            out_b.append(f"[{cb}]")
    return "".join(out_a), "".join(out_b)

def show_tokens_side_by_side(text: str, attacked: str, tok_roberta, tok_canine, width=88):
    r_a = tok_roberta.tokenize(text)
    r_b = tok_roberta.tokenize(attacked)
    c_a = tok_canine.tokenize(text)
    c_b = tok_canine.tokenize(attacked)

    print("\n" + "="*width)
    print("TEXT:")
    print(textwrap.fill(text, width))
    print("-"*width)
    print("ATTACKED:")
    print(textwrap.fill(attacked, width))
    print("-"*width)
    ma, mb = mark_char_diffs(text, attacked)
    print("DIFF (clean vs attacked):")
    print(textwrap.fill(ma, width))
    print(textwrap.fill(mb, width))
    print("-"*width)
    print("RoBERTa tokens (clean):")
    print(r_a)
    print("RoBERTa tokens (attacked):")
    print(r_b)
    print("-"*width)
    print("CANINE tokens (clean)   [character-level]:")
    print(c_a[:200], ("... (+ truncated)" if len(c_a) > 200 else ""))
    print("CANINE tokens (attacked) [character-level]:")
    print(c_b[:200], ("... (+ truncated)" if len(c_b) > 200 else ""))
    print("="*width)
