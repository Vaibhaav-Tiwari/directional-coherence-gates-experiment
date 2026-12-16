import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
MIN_RAW_TOKENS = 16
MAX_RAW_TOKENS = 64
N_TRAIN, N_VAL, N_TEST = 400, 100, 100
TOTAL_NEEDED = N_TRAIN + N_VAL + N_TEST


def build_raw_prompt(row: dict) -> str:
    """Combine Alpaca instruction and optional input into one user prompt."""
    instruction = (row.get("instruction") or "").strip()
    extra_input = (row.get("input") or "").strip()
    if extra_input:
        return f"{instruction}\n\n{extra_input}"
    return instruction


def format_for_qwen(tokenizer, user_text: str) -> tuple[str, list[int]]:
    """Wrap user text in Qwen's chat template and return formatted text + token IDs."""
    messages = [{"role": "user", "content": user_text}]
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    token_ids = tokenizer.encode(formatted_text, add_special_tokens=False)
    return formatted_text, token_ids


def main():
    rng = random.Random(SEED)
    print(f"Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Loading dataset: tatsu-lab/alpaca")
    ds = load_dataset("tatsu-lab/alpaca", split="train")

    candidates = []
    seen_texts = set()

    for idx, row in enumerate(ds):
        raw_text = build_raw_prompt(row)
        norm_key = " ".join(raw_text.lower().split())
        if not raw_text or norm_key in seen_texts:
            continue

        raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        if MIN_RAW_TOKENS <= len(raw_ids) <= MAX_RAW_TOKENS:
            seen_texts.add(norm_key)
            candidates.append({"source_idx": idx, "raw_text": raw_text, "raw_len": len(raw_ids)})

    assert len(candidates) >= TOTAL_NEEDED, (
        f"Only found {len(candidates)} prompts in [{MIN_RAW_TOKENS}, {MAX_RAW_TOKENS}] tokens."
    )

    rng.shuffle(candidates)
    selected = candidates[:TOTAL_NEEDED]

    records = []
    for i, item in enumerate(selected):
        formatted_text, input_ids = format_for_qwen(tokenizer, item["raw_text"])
        records.append(
            {
                "id": i,
                "source_idx": item["source_idx"],
                "raw_text": item["raw_text"],
                "raw_len": item["raw_len"],
                "formatted_text": formatted_text,
                "input_ids": input_ids,
                "prompt_len": len(input_ids),
            }
        )

    splits = {
        "train": records[:N_TRAIN],
        "val": records[N_TRAIN : N_TRAIN + N_VAL],
        "test": records[N_TRAIN + N_VAL : TOTAL_NEEDED],
    }

    # Strict zero-overlap verification
    train_set = {r["raw_text"] for r in splits["train"]}
    val_set = {r["raw_text"] for r in splits["val"]}
    test_set = {r["raw_text"] for r in splits["test"]}
    assert train_set.isdisjoint(val_set), "Leak between train and val!"
    assert train_set.isdisjoint(test_set), "Leak between train and test!"
    assert val_set.isdisjoint(test_set), "Leak between val and test!"

    out_path = Path("data/splits.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED,
        "tokenizer_id": MODEL_ID,
        "dataset": "tatsu-lab/alpaca",
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    out_path.write_text(json.dumps(payload, indent=2))

    lens = [r["prompt_len"] for r in records]
    print(f"Filtered pool size: {len(candidates)} unique prompts")
    print(f"Saved {TOTAL_NEEDED} prompts -> train={N_TRAIN}, val={N_VAL}, test={N_TEST}")
    print(f"Formatted prompt_len: min={min(lens)}, median={sorted(lens)[len(lens)//2]}, max={max(lens)}")
    print(f"Sample prompt [id=0]: {records[0]['raw_text'][:120]!r}")
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()