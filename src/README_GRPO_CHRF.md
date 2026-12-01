# GRPO-chrF (CS224N SonnetGPT)

Copy `sonnet_grpo_chrf.py` and optionally `test_sonnet_grpo_chrf.py` into the project root. Uses existing `datasets.SonnetsDataset` and `sonnet_generation.load_checkpoint`, `SonnetGPT.generate`. No other GRPO or rhyme scripts are needed. Requires existing PyTorch, NumPy, and SacreBLEU (already used by SFT).

Only task reward: `CHRF().sentence_score(full_poem, [matching_training_poem]).score / 100`. Full poem includes the given first 3 lines, just as in original SFT evaluation. This constant shared prefix contributes to the score and may favor text overlap over literary quality. The mean sentence chrF optimized during training is a proxy for corpus chrF, not the identical aggregation. Dev corpus chrF selects `best.pt`, including Update 0 (the untouched SFT). Dev references are used only for evaluation/selection, never training rewards. Exact prompt/full-poem overlap (normalized whitespace/case) is rejected; near duplicates or leakage in the SFT's original training cannot be excluded by this check.

The rollout uses full categorical sampling (temperature=1, top_p=1). Cached old and frozen reference action log probabilities include EOS and exclude prompt/padding. The loss is the per-response mean of the clipped surrogate and sampled reference KL, averaged over responses. No local token alignment or critic. `score_batch_size` bounds the optimization microbatch, with correctly weighted gradient accumulation per optimizer minibatch. The checkpoint format is compatible with existing SFT loading. Checkpoints save weights/metadata only, not exact optimizer/RNG resume state.

## Test

```bash
python3 -m unittest -v test_sonnet_grpo_chrf
```

Container validation: seven tests passed; real SacreBLEU test skipped because SacreBLEU was unavailable. Full two-update CPU smoke test uses a toy policy, toy dataset and mock scorer; actual GPT-2 GPU training was not run here.

## First run

```bash
python3 sonnet_grpo_chrf.py \
  --sft_checkpoint checkpoints/sonnet-sft-full3631-30epochs-lr1e5-tem1d0-best.pt \
  --log_dir logs/grpo-chrf-full3631-smoke \
  --sonnet_path data/sonnets.txt \
  --dev_path data/sonnets_held_out_dev.txt \
  --gold_path data/TRUE_sonnets_held_out_dev.txt \
  --use_gpu --seed 11711 --eval_seed 27182 \
  --updates 2 --prompts_per_batch 4 --group_size 8 \
  --mini_batch_groups 1 --grpo_epochs 2 --actor_lr 1e-6 \
  --clip_eps 0.2 --kl_coef 0.003 --max_grad_norm 1.0 \
  --max_new_tokens 256 --score_batch_size 4 \
  --temperature 1.0 --top_p 1.0 --eval_samples_per_prompt 4 \
  --eval_every 1 --save_eval_checkpoints
```

For the full run change log_dir to a fresh directory, updates to 100, and eval_every to 10. 100 updates sample 400 training indices (at most), not a full pass through 3631 poems; 3200 completions. These are initial experiment settings, not a guarantee of improved chrF. If storage is tight omit `--save_eval_checkpoints`; `best.pt` and `last.pt` always saved when applicable.

Outputs: `config.json`, `training_metrics.csv`, `training_rollouts.csv`, `predictions/dev_update_XXXX.txt` and per-sample chrF CSV, `best.pt`, `last.pt`, optional `checkpoints/update_XXXX.pt`, `summary.json`. `train_mean_reward` is 0–1; `train_mean_sentence_chrf` and `dev_chrf` are 0–100. Training reward is measured on rollouts before the current update; Dev is measured after the update. The best checkpoint can remain at Update 0 if no later score improves. Compare baseline and post-training scores using the same 12 prompts, seed and sampling configuration. For stronger evidence use independent held-out prompts and seeds; Dev selection is optimistic.
