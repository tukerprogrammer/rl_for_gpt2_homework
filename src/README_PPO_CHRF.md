# PPO-chrF (CS224N SonnetGPT)

Copy `sonnet_ppo_chrf.py` and `test_sonnet_ppo_chrf.py` into the existing project root. No changes to `sonnet_generation.py`, `datasets.py` or GPT-2, and no GRPO/rhyme script dependency. Requires the project's PyTorch, NumPy and SacreBLEU installation.

## Algorithm and comparison

The sampling, prompt/reference matching, reward function and evaluation are derived from the existing `sonnet_grpo_chrf.py`. The only task reward is `CHRF().sentence_score(full_generated_poem, [matching_training_poem]).score / 100`. The fixed prompt is included in both training and evaluation scores, as before. Dev is only used for evaluation and best-model selection, not RL reward. Exact train/Dev overlap is rejected; near-duplicates and prior SFT leakage cannot be ruled out.

PPO uses a shared GPT-2 backbone with a LayerNorm/Linear/Tanh/Linear value head (hidden width 256, last layer zero initialized). The critic and actor jointly update the backbone, with separate LR for the value-head parameters. Rewards are zero at intermediate generated actions and chrF at the last action. EOS and the generation limit end the finite episode with zero bootstrap value. GAE defaults to gamma=lambda=1, so the unnormalized advantage is terminal reward minus old value. Advantages are normalized across the rollout batch with equal response weights, not across prompt groups. Old log-probabilities, old values, returns and advantages are frozen for PPO epochs; only generated actions (including EOS if sampled) are scored. The loss is the per-response mean clipped policy loss plus 0.5 times the half-MSE value loss and 0.003 times the sampled reference KL used by GRPO-chrF. KL is a differentiable regularizer, not a GAE reward. No entropy bonus or value clipping. Actor and critic gradients are jointly norm-clipped. `score_batch_size` sets the gradient accumulation microbatch, not the optimizer minibatch size.

`group_size` is the number of samples per prompt for data-budget matching only; PPO shuffles individual responses, not whole groups. 4 prompts x 8 completions = 32 responses/update. 2 PPO epochs x 4 minibatches = 8 optimizer steps/update. 100 updates = 3200 rollouts and 800 optimizer steps, sampling 400 training indices (not all 3631). These settings are a controlled starting point, not a guarantee of improvement. PPO has extra critic parameters and computation, so equal rollout counts/optimizer steps do not mean identical compute.

## Tests

```bash
python3 -m unittest -v test_sonnet_ppo_chrf
```

Local CPU validation: 7 passed, 1 skipped (SacreBLEU missing from validation environment). Tests cover reward normalization with a mock scorer, terminal GAE, actor/value gradient directions and clipping, correct reference binding, action log-probability consistency, split guard, prompt cycling, two-update mock CPU training, actor/critic checkpoint updates and evaluation-only mode. No actual GPT-2 GPU checkpoint was available for validation.

## Smoke test

```bash
python3 sonnet_ppo_chrf.py \
  --sft_checkpoint checkpoints/sonnet-sft-full3631-30epochs-lr1e5-tem1d0-best.pt \
  --log_dir logs/ppo-chrf-full3631-smoke \
  --sonnet_path data/sonnets.txt \
  --dev_path data/sonnets_held_out_dev.txt \
  --gold_path data/TRUE_sonnets_held_out_dev.txt \
  --use_gpu --seed 11711 --eval_seed 27182 \
  --updates 2 --prompts_per_batch 4 --group_size 8 \
  --mini_batch_size 8 --ppo_epochs 2 --score_batch_size 4 \
  --actor_lr 1e-6 --value_lr 1e-4 --value_coef 0.5 --critic_width 256 \
  --gamma 1.0 --gae_lambda 1.0 --clip_eps 0.2 --kl_coef 0.003 \
  --max_grad_norm 1.0 --max_new_tokens 256 \
  --temperature 1.0 --top_p 1.0 --eval_samples_per_prompt 4 \
  --eval_every 1 --logprob_tolerance 0.03 --save_eval_checkpoints
```

For the formal run change `--updates 100 --eval_every 10 --log_dir logs/ppo-chrf-full3631-lr1e6-u100`. Use a fresh directory for each experiment. Update 0 evaluates the unchanged SFT model. Check that it reproduces the prior GRPO baseline 41.8177 (same files, model and evaluation settings; hardware/software differences can affect sampling). `best.pt` is selected by Dev corpus chrF, including Update 0. `last.pt` is final. Checkpoints contain actor weights under `model`, original SFT metadata under `args`, and the critic under `value_head`; they are compatible with the SFT loader for inference. Optimizer/RNG state is not saved for exact resume. `--save_eval_checkpoints` is optional and consumes extra disk space.

## Evaluation only (no training)

```bash
python3 sonnet_ppo_chrf.py \
  --sft_checkpoint logs/ppo-chrf-full3631-lr1e6-u100/best.pt \
  --log_dir logs/eval-ppo-k32-seed31415 \
  --dev_path data/sonnets_held_out_dev.txt \
  --gold_path data/TRUE_sonnets_held_out_dev.txt \
  --use_gpu --eval_only --eval_seed 31415 \
  --eval_samples_per_prompt 32 --temperature 1.0 --top_p 1.0 --max_new_tokens 256
```

Repeat with SFT and GRPO checkpoints and fresh output directories, same evaluation settings. The evaluation-only loader ignores critic weights and does not construct a critic, reference model or optimizer. 32 samples per prompt = 384 samples per model on 12 distinct prompts. This reduces sampling uncertainty but does not increase independent prompt count. Dev best selection is optimistic; independent held-out prompts are preferred.

## Logs

`config.json`, `training_metrics.csv`, `training_rollouts.csv`, `summary.json`, `best.pt`, `last.pt`, optional `checkpoints/update_XXXX.pt`, `predictions/dev_update_XXXX.txt` and per-sample chrF CSV. Evaluation-only writes `eval_summary.json` and predictions. `train_mean_sentence_chrf` measures pre-update rollouts; `dev_chrf` measures post-update corpus chrF. Additional PPO metrics: `value_loss` (unweighted half-MSE), `train_mean_value`, `train_mean_return`, `train_raw_advantage_std`, `train_explained_variance` (pre-update, pooled generated-token values; blank for constant returns). Negative explained variance is possible. `train_mixed_group_rate` is diagnostic only and not used for PPO advantages.
