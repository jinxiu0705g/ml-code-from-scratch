"""Create a personal scratch directory with a single method removed."""
import argparse
import ast
from pathlib import Path

TOPICS = {
    **{f: "basics:" + f for f in ("softmax", "softmax_backward", "log_softmax",
                                  "cross_entropy", "kl", "kl_logits", "layer_norm", "rms_norm")},
    **{f: "decoding:" + f for f in ("topk", "top_k_filter", "top_p_filter", "sample")},
    "sdpa": "attention:sdpa",
    "tiled": "attention:tiled_attention",
    "heads": "attention:split_heads",
    "gqa": "attention:MultiHeadAttention.attend",
    "cross": "attention:MultiHeadAttention.project",
    "cache": "attention:MultiHeadAttention.decode",
    "rope": "attention:rope",
    "mla": "attention:LatentAttention.forward",
    "block": "attention:TransformerBlock.forward",
    **{f: "alignment:" + f for f in ("dpo", "gae", "ppo", "value_loss",
                                      "group_advantage", "grpo", "dapo", "gspo")},
}


def exercise(source, method):
    node = ast.parse(source)
    for part in method.split("."):
        node = next(child for child in node.body if getattr(child, "name", None) == part)
    start = node.body[1] if ast.get_docstring(node) else node.body[0]
    lines = source.splitlines(keepends=True)
    lines[start.lineno - 1:node.end_lineno] = [
        " " * start.col_offset + 'raise NotImplementedError("Your turn")\n'
    ]
    return "".join(lines)


def create(name):
    root = Path(__file__).resolve().parent
    target = root / "drills" / name
    if target.exists():
        raise SystemExit(f"Already exists: {target}. Your work was preserved.")
    module, method = TOPICS[name].split(":")
    src, test = f"{module}.py", f"test_{module}.py"
    code = exercise((root / src).read_text(encoding="utf-8"), method)
    target.mkdir(parents=True)
    (target / src).write_text(code, encoding="utf-8")
    (target / test).write_bytes((root / test).read_bytes())
    print(f"Edit drills/{name}/{src} -> {method}")
    print(f"cd drills/{name}")
    print("python -m unittest -v")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    def normalize(name):
        name = name.lower().replace("-", "_")
        return {"top_k": "topk", "top_p": "top_p_filter"}.get(name, name)

    parser.add_argument("topic", type=normalize, choices=TOPICS)
    create(parser.parse_args().topic)
