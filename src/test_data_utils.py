# src/test_data_utils.py
import json
from collections.abc import Mapping
from pathlib import Path
import torch


def _extract_ids_from_chat(out) -> list[int]:
    if isinstance(out, Mapping) or hasattr(out, "input_ids"):
        ids = out["input_ids"]
        return ids[0].tolist() if isinstance(ids, torch.Tensor) and ids.ndim == 2 else list(ids)
    if isinstance(out, torch.Tensor):
        return out[0].tolist() if out.ndim == 2 else out.tolist()
    return list(out)


def _record_to_prompt_ids(rec, tokenizer) -> list[int]:
    if isinstance(rec, dict):
        if "prefix_ids" in rec:
            v = rec["prefix_ids"]
            return v.tolist() if isinstance(v, torch.Tensor) else list(v)
        if "input_ids" in rec:
            v = rec["input_ids"]
            return v.tolist() if isinstance(v, torch.Tensor) else list(v)
        if "formatted_prompt" in rec:
            return tokenizer.encode(rec["formatted_prompt"], add_special_tokens=False)
        if "messages" in rec:
            return _extract_ids_from_chat(
                tokenizer.apply_chat_template(rec["messages"], tokenize=True, add_generation_prompt=True)
            )
        txt = rec.get("prompt") or rec.get("text") or rec.get("instruction") or rec.get("question")
    else:
        txt = str(rec)

    assert txt is not None, f"Unrecognized prompt record keys: {list(rec.keys()) if isinstance(rec, dict) else type(rec)}"
    if "<|im_start|>" in txt:
        return tokenizer.encode(txt, add_special_tokens=False)
    return _extract_ids_from_chat(
        tokenizer.apply_chat_template([{"role": "user", "content": txt}], tokenize=True, add_generation_prompt=True)
    )


def load_test_prompt_ids(tokenizer, max_n: int = 100) -> list[list[int]]:
    data_dir = Path("data")
    files = sorted(data_dir.glob("*")) if data_dir.exists() else []
    # Prioritize files with 'test' or 'split' in their name
    files = sorted(files, key=lambda p: (0 if "test" in p.name else (1 if "split" in p.name else 2), p.name))

    records = None
    used_file = None

    for path in files:
        if path.is_dir():
            continue
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if rows:
                if isinstance(rows[0], dict) and "split" in rows[0]:
                    test_rows = [r for r in rows if r.get("split") == "test"]
                    records = test_rows if test_rows else rows[-max_n:]
                else:
                    records = rows
                used_file = path
                break
        elif path.suffix == ".json":
            obj = json.loads(path.read_text())
            if isinstance(obj, dict):
                if "splits" in obj and isinstance(obj["splits"], dict) and "test" in obj["splits"]:
                    records = obj["splits"]["test"]
                else:
                    for key in ["test", "test_prompts", "test_items", "eval", "prompts", "items", "data"]:
                        if key in obj and isinstance(obj[key], list) and obj[key]:
                            records = obj[key]
                            break
            elif isinstance(obj, list) and obj:
                if isinstance(obj[0], dict) and "split" in obj[0]:
                    test_rows = [r for r in obj if r.get("split") == "test"]
                    records = test_rows if test_rows else obj[-max_n:]
                elif len(obj) >= 600:
                    records = obj[500:600]
                else:
                    records = obj
            if records:
                used_file = path
                break
        elif path.suffix == ".pt":
            obj = torch.load(path, weights_only=False)
            if isinstance(obj, dict):
                for key in ["test", "test_items", "items"]:
                    if key in obj and len(obj[key]) > 0:
                        records = obj[key]
                        used_file = path
                        break
            if records:
                break

    assert records is not None and len(records) > 0, f"Could not locate test prompts in {[p.name for p in files]}"
    records = records[:max_n]
    print(f"Loaded {len(records)} test prompts from {used_file}")
    return [_record_to_prompt_ids(r, tokenizer) for r in records]