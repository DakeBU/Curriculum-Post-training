#!/usr/bin/env python3
"""
Debug script to verify that training/eval use the same prompt rendering logic.

This is useful when reproducing UFT-style datasets where `prompt` may be:
  - a preformatted single string stored in chat[0]["content"] (already contains "User:"/"Assistant:")
  - a real multi-turn chat list that needs `tokenizer.apply_chat_template`
"""

import argparse

import pandas as pd

from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", type=str)
    parser.add_argument("--parquet", required=True, type=str)
    parser.add_argument("--max_prompt_length", default=256, type=int)
    parser.add_argument("--num", default=2, type=int)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    df = pd.read_parquet(args.parquet)
    print(f"[debug] Loaded {args.parquet} rows={len(df)}")

    for i in range(min(args.num, len(df))):
        row = df.iloc[i].to_dict()
        chat = row.get("prompt")
        if hasattr(chat, "tolist"):
            chat = chat.tolist()

        # Replicate RLHFDataset prompt rendering decision.
        def looks_preformatted(s: str) -> bool:
            markers = ("A conversation between User and Assistant", "User:", "Assistant:")
            return any(m in s for m in markers)

        full_prompt = None
        if isinstance(chat, (list, tuple)) and len(chat) > 0 and all(isinstance(m, dict) for m in chat):
            if len(chat) > 1:
                try:
                    full_prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                except Exception:
                    parts = []
                    for m in chat:
                        role = str(m.get("role", "user")).strip()
                        content = str(m.get("content", ""))
                        parts.append(f"{role}: {content}")
                    full_prompt = "\n".join(parts) + "\nassistant:"
            else:
                content0 = str(chat[0].get("content", ""))
                role0 = str(chat[0].get("role", "")).strip().lower()
                if looks_preformatted(content0):
                    full_prompt = content0
                else:
                    if role0 in {"user", "system", "assistant"}:
                        try:
                            full_prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                        except Exception:
                            full_prompt = content0
                    else:
                        full_prompt = content0
        if full_prompt is None:
            full_prompt = str(chat)

        ids = tok(full_prompt, add_special_tokens=False, truncation=True, max_length=args.max_prompt_length)["input_ids"]
        print("\n" + "=" * 80)
        print(f"[row {i}] prompt_tokens={len(ids)}")
        print(full_prompt[:800])


if __name__ == "__main__":
    main()

