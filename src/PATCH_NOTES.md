# GRPO-Rhyme v2 Unicode alignment fix

Replace `sonnet_grpo_rhyme_v2.py` and `test_sonnet_grpo_rhyme_v2.py` in the project root. Keep the existing v1 `sonnet_grpo_rhyme.py` and `sonnet_rhyme.py`.

This patch replaces prefix-based incremental text decoding with byte-level mapping of the original sampled GPT-2 token IDs. It handles UTF-8 characters spanning multiple tokens, invalid and incomplete byte sequences, and EOS without changing the rewards, advantages, optimizer or evaluation logic. It validates that the reconstructed text equals the tokenizer's full decode. It is intended for the project's slow `transformers.GPT2Tokenizer` with `byte_decoder`; other non-prefix-stable tokenizers are not supported by the fallback.

Tests: 9 unit tests passed (including 3 new regression tests using a mock byte-level tokenizer); Python compilation passed; 10,000 random byte sequences tested with replace and ignore decoding. Real GPT-2 checkpoint / GPU training has not been tested here.

Use a fresh log directory. The existing best.pt contains weights only and cannot reproduce an exact optimizer/RNG resume. Restart from the original SFT checkpoint for a controlled comparison.
