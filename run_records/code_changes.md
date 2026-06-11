# Code Adjustment Record

- Kept the 64M Dense model architecture and training framework unchanged.
- Kept the official mainline training data route: `pretrain_t2t.jsonl` + `sft_t2t.jsonl`.
- Updated runtime/SFT system prompts and UI/API display names from the original project name to `mygpt`.
- Added explicit self-identity wording: `菲菲菲非常美丽的大巨兔12138`.
- Did not retrain the tokenizer, following the project recommendation to keep tokenizer reuse stable.
