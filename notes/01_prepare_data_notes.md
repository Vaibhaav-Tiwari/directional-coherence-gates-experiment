`build_raw_prompt`: strips leading and trailing spaces from both the strings.

in `main()`, `norm_key = " ".join(raw_text.lower().split())` normalizes case and whitespace.
`tokenizer.encode(raw_text, add_special_tokens=False)` couunts raw tokens, we keep only 16 to 64 raw tokens cause short prompts keep full-seq caching under 300MB and keep lora below 9GB

`format_for_qwen(tokenizer, user_text)` : so qwen2.5-.05b-instruct expects caht role tags (<|im_start|>user ... <|im_end|> <|im_start|>assistant\n) so `apply_chat_template` inserts those tags so the model answers cleanly during greedy decode

then we slice the shuffled list into 400 train, 100 val and 100 test records. 3 `assert....isdisjoint(...)` checks verify zero prompt overlap across all 3 tests.

### the o/p ![output](assets/image-4.png)
600 unique prompts , lengths 45 to 93 tokens 