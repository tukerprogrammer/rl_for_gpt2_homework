"""Metrics shared by the SFT/PPO comparison (and a future GRPO script)."""
import csv
import json
from pathlib import Path
from statistics import mean

from sonnet_rewards import count_lines, line_reward


def structure_metrics(poems, reward_mode='binary', alpha=0.5, binary_weight=0.5):
    if not poems:
        raise ValueError('No poems to evaluate')
    counts = [count_lines(p) for p in poems]
    # Quality diagnostics only; do not alter the reward or generated text.
    lines = []
    for p in poems:
        lines.extend([line.strip() for line in p.splitlines() if line.strip()][3:])
    words = [len(line.split()) for line in lines]
    return {
        '14_line_rate': mean(n == 14 for n in counts),
        '14_line_count': sum(n == 14 for n in counts),
        'count': len(poems), 'line_counts': counts,
        'line_mae': mean(abs(n - 14) for n in counts),
        'mean_lines': mean(counts),
        'mean_reward': mean(line_reward(p, reward_mode, alpha, binary_weight) for p in poems),
        'mean_words_per_line': mean(words) if words else 0.0,
        'short_line_rate': mean(w < 4 for w in words) if words else 0.0,
    }


def prefixed_metrics(prefix, metrics):
    return {prefix + k: v for k, v in metrics.items()}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_row(writer, stream, row):
    writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                     for k, v in row.items()})
    stream.flush()


STRUCTURE_FIELDS = ['14_line_rate', '14_line_count', 'count', 'line_counts',
                    'line_mae', 'mean_lines', 'mean_reward', 'mean_words_per_line', 'short_line_rate']
METRIC_FIELDS = ['update', 'rollout_seconds', 'optimization_seconds', 'eval_seconds',
                 'elapsed_seconds', 'peak_gpu_memory_mb', 'rollout_tokens', 'train_eos_rate',
                 'train_limit_rate', 'train_reference_kl', 'train_mean_return',
                 'policy_loss', 'value_loss', 'total_loss', 'approx_kl', 'clip_fraction',
                 'value_explained_variance',
                 'grad_norm', 'initial_logprob_max_error', 'optimizer_steps', 'dev_chrf',
                 'dev_eos_rate', 'dev_limit_rate', 'is_best', 'prediction_path'] + [
                    prefix + field for prefix in ('train_', 'dev_') for field in STRUCTURE_FIELDS]
