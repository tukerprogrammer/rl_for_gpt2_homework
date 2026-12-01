"""GRPO-chrF: only sentence-level full-poem chrF as task reward.

Uses the existing CS224N SonnetGPT checkpoint and tokenizer. No critic,
no rhyme scorer, no line reward, no token-to-character alignment.
Training uses full categorical sampling; Dev uses the existing generate API.
"""
import argparse
import copy
import csv
import json
import math
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn



@dataclass
class Completion:
    group_id: int
    ids: torch.Tensor
    prompt_len: int
    old_logp: torch.Tensor
    poem: str
    reward: float
    stop: str
    ref_logp: torch.Tensor = None
    advantage: float = 0.0

    @property
    def n_actions(self):
        return int(self.ids.numel() - self.prompt_len)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@contextmanager
def isolated_eval_rng(seed):
    """Run each evaluation with the same RNG seed without consuming train RNG."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        seed_everything(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def training_prompt(poem):
    lines = [line.strip() for line in poem.splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError("Training poem has fewer than three non-empty lines")
    return "\n".join(lines[:3])


def encode_prompt(tokenizer, prompt):
    prefix = prompt.rstrip() + "\n"
    ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if ids.numel() == 0:
        raise ValueError("Empty prompt")
    return ids.cpu().long()


class PromptCycler:
    """Shuffle without replacement across cycles, returning a fresh prompt batch."""
    def __init__(self, n, seed=None):
        self.n = n
        self.order = list(range(n))
        self.position = n
        self.rng = random.Random(seed)
        self.rng.shuffle(self.order)

    def next(self, batch_size):
        batch = []
        chosen = set()
        while len(batch) < batch_size:
            if self.position >= self.n:
                self.rng.shuffle(self.order)
                self.position = 0
            idx = self.order[self.position]
            self.position += 1
            if idx not in chosen:
                batch.append(idx)
                chosen.add(idx)
        return batch


@torch.no_grad()
def collect_group_rollouts(policy, prompts, references, scorer, args, device):
    """Sample G responses per prompt from the full T=1, top-p=1 policy."""
    if not prompts or len(prompts) != len(references):
        raise ValueError("Expected one training reference per prompt")
    policy.eval()
    tokenizer = policy.tokenizer
    prefix_ids = [encode_prompt(tokenizer, p) for p in prompts]
    group_ids = [gid for gid in range(len(prompts)) for _ in range(args.group_size)]
    repeated_prompts = [p for p in prompts for _ in range(args.group_size)]
    prefix_ids = [ids for ids in prefix_ids for _ in range(args.group_size)]

    batch_size = len(prefix_ids)
    prompt_lens = torch.tensor([x.numel() for x in prefix_ids], device=device)
    context_limit = int(policy.gpt.config.max_position_embeddings)
    limits = torch.minimum(
        torch.full_like(prompt_lens, args.max_new_tokens), context_limit - prompt_lens
    )
    if bool((limits < 1).any()):
        raise ValueError("At least one prompt leaves no generation budget")

    width = min(context_limit, max(x.numel() for x in prefix_ids) + args.max_new_tokens)
    eos_id = int(tokenizer.eos_token_id)
    ids = torch.full((batch_size, width), eos_id, dtype=torch.long, device=device)
    for i, prefix in enumerate(prefix_ids):
        ids[i, :prefix.numel()] = prefix.to(device)

    lengths = prompt_lens.clone()
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    stopped_by_eos = torch.zeros(batch_size, dtype=torch.bool, device=device)
    old_logps = torch.zeros((batch_size, args.max_new_tokens), dtype=torch.float32, device=device)
    positions = torch.arange(width, device=device)
    rows = torch.arange(batch_size, device=device)

    for step in range(args.max_new_tokens):
        if not bool(active.any()):
            break
        current_width = int(lengths.max().item())
        attention_mask = (positions[:current_width].unsqueeze(0) < lengths.unsqueeze(1)).long()
        hidden = policy.gpt(ids[:, :current_width], attention_mask)["last_hidden_state"]
        last_hidden = hidden[rows, lengths - 1]
        active_rows = rows[active]
        logits = policy.gpt.hidden_state_to_token(last_hidden[active_rows]).float()
        token_logps = F.log_softmax(logits, dim=-1)
        sampled = torch.multinomial(token_logps.exp(), 1).squeeze(1)
        selected_logps = token_logps.gather(1, sampled[:, None]).squeeze(1)
        old_logps[active_rows, step] = selected_logps
        ids[active_rows, lengths[active_rows]] = sampled
        lengths[active_rows] += 1
        generated_steps = lengths[active_rows] - prompt_lens[active_rows]
        terminal = (sampled == eos_id) | (generated_steps >= limits[active_rows])
        stopped_by_eos[active_rows] = sampled == eos_id
        active[active_rows] = ~terminal

    ids_cpu = ids.cpu()
    lengths_cpu = lengths.cpu().tolist()
    old_logps_cpu = old_logps.cpu()
    eos_flags = stopped_by_eos.cpu().tolist()
    completions = []
    for i, prompt_ids in enumerate(prefix_ids):
        seq = ids_cpu[i, :lengths_cpu[i]].clone()
        n_actions = seq.numel() - prompt_ids.numel()
        if n_actions < 1:
            raise RuntimeError("Rollout contains no generated actions")
        poem = tokenizer.decode(
            seq.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).rstrip()
        if not poem.startswith(repeated_prompts[i].rstrip()):
            raise ValueError("Generated text failed to preserve its prompt")
        reward = chrf_reward(scorer, poem, references[group_ids[i]])
        completions.append(Completion(
            group_id=group_ids[i], ids=seq, prompt_len=int(prompt_ids.numel()),
            old_logp=old_logps_cpu[i, :n_actions].clone(), poem=poem,
            reward=reward,
            stop="eos" if eos_flags[i] else "limit",
        ))
    return completions


def score_actions(policy, completions, device):
    """Recompute selected action log-probabilities; prompt tokens are excluded."""
    if not completions:
        return []
    width = max(c.ids.numel() for c in completions)
    batch_size = len(completions)
    eos_id = int(policy.tokenizer.eos_token_id)
    ids = torch.full((batch_size, width), eos_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(ids)
    action_mask = torch.zeros((batch_size, width - 1), dtype=torch.bool, device=device)
    for i, completion in enumerate(completions):
        end = completion.ids.numel()
        ids[i, :end] = completion.ids.to(device)
        attention_mask[i, :end] = 1
        action_mask[i, completion.prompt_len - 1:end - 1] = True
    hidden = policy.gpt(ids, attention_mask)["last_hidden_state"][:, :-1][action_mask]
    targets = ids[:, 1:][action_mask]
    logits = policy.gpt.hidden_state_to_token(hidden).float()
    selected = F.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    return list(torch.split(selected, [c.n_actions for c in completions]))


def score_actions_in_chunks(policy, completions, device, chunk_size):
    result = []
    for start in range(0, len(completions), chunk_size):
        result.extend(score_actions(policy, completions[start:start + chunk_size], device))
    return result


def group_relative_advantages(completions, group_size, eps=1e-8):
    groups = {}
    for completion in completions:
        groups.setdefault(completion.group_id, []).append(completion)
    expected_ids = list(range(len(groups)))
    if sorted(groups) != expected_ids:
        raise ValueError("Group IDs must be contiguous and start at zero")
    group_stds = []
    mixed_groups = 0
    zero_variance_groups = 0
    for gid in expected_ids:
        group = groups[gid]
        if len(group) != group_size:
            raise ValueError("Incorrect number of completions in group {}".format(gid))
        rewards = torch.tensor([c.reward for c in group], dtype=torch.float32)
        if not bool(torch.isfinite(rewards).all()):
            raise FloatingPointError("Non-finite chrF reward")
        mean_reward = rewards.mean()
        std_reward = rewards.std(unbiased=False)
        group_stds.append(float(std_reward))
        if float(rewards.max() - rewards.min()) > eps:
            mixed_groups += 1
        if float(std_reward) < eps:
            zero_variance_groups += 1
            advantages = torch.zeros_like(rewards)
        else:
            advantages = (rewards - mean_reward) / (std_reward + eps)
        for completion, advantage in zip(group, advantages.tolist()):
            completion.advantage = float(advantage)
    all_rewards = [c.reward for c in completions]
    all_advantages = [c.advantage for c in completions]
    n_groups = len(groups)
    return {
        "train_group_count": n_groups,
        "train_mixed_group_rate": mixed_groups / n_groups,
        "train_zero_variance_group_rate": zero_variance_groups / n_groups,
        "train_mean_group_reward_std": sum(group_stds) / n_groups,
        "train_mean_reward": sum(all_rewards) / len(all_rewards),
        "train_reward_std": float(torch.tensor(all_rewards).std(unbiased=False)),
        "train_advantage_abs_mean": sum(abs(x) for x in all_advantages) / len(all_advantages),
        "train_advantage_std": float(torch.tensor(all_advantages).std(unbiased=False)),
    }


@torch.no_grad()
def prepare_grpo_rollouts(policy, reference, completions, args, device):
    policy.eval()
    reference.eval()
    ref_logps = score_actions_in_chunks(reference, completions, device, args.score_batch_size)
    current_logps = score_actions_in_chunks(policy, completions, device, args.score_batch_size)
    max_error = 0.0
    kl_values = []
    for completion, ref_lp, current_lp in zip(completions, ref_logps, current_logps):
        cached = completion.old_logp.to(device)
        error = (current_lp.detach() - cached).abs().max().item()
        if not math.isfinite(error) or not bool(torch.isfinite(ref_lp).all()):
            raise FloatingPointError("Non-finite policy/reference log probability")
        max_error = max(max_error, error)
        completion.ref_logp = ref_lp.detach().cpu().clone()
        log_ref_minus_old = ref_lp - completion.old_logp.to(device)
        kl = torch.expm1(log_ref_minus_old.clamp(max=20.0)) - log_ref_minus_old
        kl_values.append(kl.detach().cpu())
    if max_error > args.logprob_tolerance:
        raise RuntimeError(
            "Rollout/scoring log-probability mismatch {:.6g}; check dropout and masking".format(max_error)
        )
    group_stats = group_relative_advantages(completions, args.group_size)
    mean_kl = torch.cat(kl_values).mean().item()
    return max_error, mean_kl, group_stats


def compute_grpo_loss(new_logps, completions, args):
    if len(new_logps) != len(completions) or not completions:
        raise ValueError("new_logps and completions must have equal nonzero lengths")
    response_surrogates, response_kls, response_approx_kls, response_clip_fractions = [], [], [], []
    for new_lp, completion in zip(new_logps, completions):
        old_lp = completion.old_logp.to(new_lp.device).float().detach()
        ref_lp = completion.ref_logp.to(new_lp.device).float().detach()
        if new_lp.shape != old_lp.shape or new_lp.shape != ref_lp.shape:
            raise ValueError("New, old and reference log probabilities must align")
        advantage = new_lp.new_tensor(completion.advantage).detach()
        log_ratio = new_lp.float() - old_lp
        ratio = torch.exp(log_ratio)
        unclipped = ratio * advantage
        clipped = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * advantage
        surrogate = torch.minimum(unclipped, clipped)
        log_ref_minus_policy = ref_lp - new_lp.float()
        kl = torch.expm1(log_ref_minus_policy.clamp(max=20.0)) - log_ref_minus_policy
        approx_kl = (ratio - 1.0) - log_ratio
        clip_fraction = ((ratio - 1.0).abs() > args.clip_eps).float()
        response_surrogates.append(surrogate.mean())
        response_kls.append(kl.mean())
        response_approx_kls.append(approx_kl.mean())
        response_clip_fractions.append(clip_fraction.mean())
    mean_surrogate = torch.stack(response_surrogates).mean()
    mean_kl = torch.stack(response_kls).mean()
    policy_loss = -mean_surrogate
    kl_loss = args.kl_coef * mean_kl
    total_loss = policy_loss + kl_loss
    if not bool(torch.isfinite(total_loss)):
        raise FloatingPointError("Non-finite GRPO loss")
    return total_loss, {
        "policy_loss": policy_loss,
        "kl_loss": kl_loss,
        "total_loss": total_loss,
        "approx_kl": torch.stack(response_approx_kls).mean().detach(),
        "clip_fraction": torch.stack(response_clip_fractions).mean().detach(),
        "objective_kl": mean_kl.detach(),
    }


def grpo_update(policy, optimizer, completions, args, device):
    """Shuffle complete prompt groups; each minibatch contains whole groups."""
    policy.eval()
    group_ids = sorted({c.group_id for c in completions})
    group_map = {gid: [c for c in completions if c.group_id == gid] for gid in group_ids}
    sums, total_responses, optimizer_steps = {}, 0, 0
    for _ in range(args.grpo_epochs):
        order = group_ids.copy()
        random.shuffle(order)
        for start in range(0, len(order), args.mini_batch_groups):
            selected = order[start:start + args.mini_batch_groups]
            batch = [c for gid in selected for c in group_map[gid]]
            optimizer.zero_grad(set_to_none=True)
            n = len(batch)
            for offset in range(0, n, args.score_batch_size):
                chunk = batch[offset:offset + args.score_batch_size]
                new_logps = score_actions(policy, chunk, device)
                loss, metrics = compute_grpo_loss(new_logps, chunk, args)
                # Each response has equal weight within the optimizer minibatch.
                (loss * (len(chunk) / n)).backward()
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.0) + float(value.detach()) * len(chunk)
                del loss, metrics, new_logps
            grad_norm = nn.utils.clip_grad_norm_(
                policy.parameters(), args.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            sums["grad_norm"] = sums.get("grad_norm", 0.0) + float(grad_norm.detach()) * n
            total_responses += n
            optimizer_steps += 1
    return {
        **{key: value / total_responses for key, value in sums.items()},
        "optimizer_steps": optimizer_steps,
    }


def chrf_reward(scorer, poem, reference):
    """Same CHRF defaults as the SFT evaluator; normalize 0..100 to 0..1."""
    value = float(scorer.sentence_score(poem, [reference]).score) / 100.0
    if not math.isfinite(value) or not -1e-7 <= value <= 1.0 + 1e-7:
        raise ValueError("Invalid chrF reward: {}".format(value))
    return min(1.0, max(0.0, value))


def canonical(text):
    return " ".join(text.casefold().split())


def prepare_data(train_poems, dev_prompts, dev_refs):
    """Bind each train prompt to its own full poem; reject exact split overlap."""
    if not train_poems or not dev_prompts or len(dev_prompts) != len(dev_refs):
        raise ValueError("Empty training/Dev data or mismatched Dev counts")
    train_prompts = []
    for poem in train_poems:
        if len([x for x in poem.splitlines() if x.strip()]) < 4:
            raise ValueError("Training poem has no continuation")
        train_prompts.append(training_prompt(poem))
    for i, (prompt, ref) in enumerate(zip(dev_prompts, dev_refs)):
        if len([x for x in prompt.splitlines() if x.strip()]) != 3:
            raise ValueError("Dev prompt {} must contain three lines".format(i))
        if canonical(prompt) != canonical(training_prompt(ref)):
            raise ValueError("Dev prompt/reference mismatch at index {}".format(i))
    if ({canonical(p) for p in train_prompts} & {canonical(p) for p in dev_prompts}
            or {canonical(p) for p in train_poems} & {canonical(p) for p in dev_refs}):
        raise ValueError("Training/Dev overlap detected; clean the data split")
    return train_prompts


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, policy, sft_args, args, update):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "args": sft_args,
                "grpo_chrf_args": vars(args).copy(), "grpo_chrf_update": update,
                "initial_checkpoint": args.sft_checkpoint}, path)
    print("Saved GRPO-chrF checkpoint: {}".format(path), flush=True)


@torch.no_grad()
def evaluate(args, policy, scorer, dev_prompts, dev_refs, log_dir, update, device):
    policy.eval()
    poems, refs, rows = [], [], []
    with isolated_eval_rng(args.eval_seed):
        for pid, (prompt, ref) in enumerate(zip(dev_prompts, dev_refs)):
            encoding = encode_prompt(policy.tokenizer, prompt).unsqueeze(0).to(device)
            for sid in range(args.eval_samples_per_prompt):
                _, poem = policy.generate(encoding, temperature=args.temperature,
                                          top_p=args.top_p, max_length=args.max_new_tokens)
                if not poem.startswith(prompt.rstrip() + "\n"):
                    raise ValueError("Generation did not preserve Dev prompt {}".format(pid))
                poem = poem.rstrip()
                score = chrf_reward(scorer, poem, ref) * 100.0
                poems.append(poem)
                refs.append(ref)
                rows.append({"prompt_id": pid, "sample_id": sid, "sentence_chrf": score})
    pred = log_dir / "predictions" / "dev_update_{:04d}.txt".format(update)
    pred.parent.mkdir(parents=True, exist_ok=True)
    with pred.open("w", encoding="utf-8") as f:
        f.write("-- GRPO-chrF Dev predictions --\n\n")
        for i, poem in enumerate(poems):
            f.write("prompt={} sample={}\n{}\n\n".format(rows[i]["prompt_id"], rows[i]["sample_id"], poem))
    with pred.with_name(pred.stem + "_chrf_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    score = float(scorer.corpus_score(poems, [refs]).score)
    # Same corpus aggregation as SFT, with repeated references if K > 1.
    return {"dev_chrf": score,
            "dev_mean_sentence_chrf": float(np.mean([r["sentence_chrf"] for r in rows])),
            "dev_prompt_count": len(dev_prompts), "dev_samples_per_prompt": args.eval_samples_per_prompt,
            "dev_total_samples": len(poems)}, str(pred)


METRIC_FIELDS = [
    "update", "train_mean_reward", "train_mean_sentence_chrf", "train_corpus_chrf",
    "train_reward_std", "train_group_count", "train_mixed_group_rate", "train_zero_variance_group_rate",
    "train_mean_group_reward_std", "train_advantage_abs_mean", "train_advantage_std",
    "train_reference_kl", "initial_logprob_max_error", "train_completions", "rollout_tokens",
    "train_eos_rate", "policy_loss", "kl_loss", "total_loss", "objective_kl", "approx_kl",
    "clip_fraction", "grad_norm", "optimizer_steps", "dev_chrf", "dev_mean_sentence_chrf",
    "dev_prompt_count", "dev_samples_per_prompt", "dev_total_samples", "is_best", "prediction_path",
    "rollout_seconds", "optimization_seconds", "eval_seconds", "elapsed_seconds", "peak_gpu_memory_mb",
]


def train(args):
    from datasets import SonnetsDataset
    from sonnet_generation import load_checkpoint
    from sacrebleu.metrics import CHRF

    seed_everything(args.seed)
    start = time.perf_counter()
    device = torch.device("cuda" if args.use_gpu else "cpu")
    log_dir = Path(args.log_dir)
    if not Path(args.sft_checkpoint).is_file():
        raise FileNotFoundError(args.sft_checkpoint)
    for p in (args.sonnet_path, args.dev_path, args.gold_path):
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    if log_dir.exists() and any(log_dir.iterdir()):
        raise ValueError("Log directory already contains files: {}".format(log_dir))
    log_dir.mkdir(parents=True, exist_ok=True)
    load_args = argparse.Namespace(checkpoint_path=args.sft_checkpoint, tokenizer_path=args.tokenizer_path, use_gpu=False)
    policy = load_checkpoint(load_args).to(device).eval()
    saved = torch.load(args.sft_checkpoint, map_location="cpu", weights_only=False)
    sft_args = dict(saved["args"]) if isinstance(saved["args"], dict) else vars(saved["args"]).copy()
    del saved
    if args.tokenizer_path:
        sft_args["tokenizer_path"] = args.tokenizer_path
    train_poems = [p for _, p in SonnetsDataset(args.sonnet_path, tokenizer=policy.tokenizer)]
    dev_prompts = [p for _, p in SonnetsDataset(args.dev_path, tokenizer=policy.tokenizer)]
    dev_refs = [p for _, p in SonnetsDataset(args.gold_path, tokenizer=policy.tokenizer)]
    train_prompts = prepare_data(train_poems, dev_prompts, dev_refs)
    if len(train_prompts) < args.prompts_per_batch:
        raise ValueError("Not enough training prompts")
    scorer = CHRF()
    reference = copy.deepcopy(policy).to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.actor_lr, weight_decay=0.0)
    cycler = PromptCycler(len(train_prompts), seed=args.seed + 1)
    write_json(log_dir / "config.json", {
        "algorithm": "GRPO-chrF", "args": vars(args), "initial_sft_args": sft_args,
        "reward": "CHRF().sentence_score(full_generated_poem, [matching_training_poem]).score / 100",
        "best_metric": "dev_chrf", "critic_enabled": False,
        "rollout_temperature": 1.0, "rollout_top_p": 1.0,
        "train_prompts": len(train_prompts), "dev_prompts": len(dev_prompts),
        "torch_version": str(torch.__version__), "device": str(device),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    print("GRPO-chrF: {} train poems, {} Dev prompts, {} responses/update".format(
        len(train_prompts), len(dev_prompts), args.prompts_per_batch * args.group_size), flush=True)
    best, best_update, best_metrics, baseline, last_metrics = -math.inf, None, None, None, None
    seen_indices = set()
    with (log_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as f, \
         (log_dir / "training_rollouts.csv").open("w", newline="", encoding="utf-8") as rf:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        rw = csv.DictWriter(rf, fieldnames=["update", "train_index", "group_id", "sample_id", "reward", "sentence_chrf", "advantage", "action_tokens", "stop"])
        rw.writeheader()
        f.flush(); rf.flush()
        for update in range(args.updates + 1):
            row = {"update": update}
            if args.use_gpu:
                torch.cuda.reset_peak_memory_stats(device)
            if update:
                indices = cycler.next(args.prompts_per_batch)
                seen_indices.update(indices)
                prompts = [train_prompts[i] for i in indices]
                refs = [train_poems[i] for i in indices]
                sync_device(device); t0 = time.perf_counter()
                completions = collect_group_rollouts(policy, prompts, refs, scorer, args, device)
                err, kl, stats = prepare_grpo_rollouts(policy, reference, completions, args, device)
                row.update(stats)
                row.update({"initial_logprob_max_error": err, "train_reference_kl": kl,
                            "train_mean_sentence_chrf": 100.0 * stats["train_mean_reward"],
                            "train_corpus_chrf": float(scorer.corpus_score([c.poem for c in completions], [[refs[c.group_id] for c in completions]]).score),
                            "train_completions": len(completions), "rollout_tokens": sum(c.n_actions for c in completions),
                            "train_eos_rate": sum(c.stop == "eos" for c in completions) / len(completions)})
                for k, c in enumerate(completions):
                    rw.writerow({"update": update, "train_index": indices[c.group_id], "group_id": c.group_id,
                                 "sample_id": k % args.group_size, "reward": c.reward, "sentence_chrf": 100*c.reward,
                                 "advantage": c.advantage, "action_tokens": c.n_actions, "stop": c.stop})
                rf.flush()
                sync_device(device); row["rollout_seconds"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                row.update(grpo_update(policy, optimizer, completions, args, device))
                sync_device(device); row["optimization_seconds"] = time.perf_counter() - t0
                print("Update {}/{}: train_chrF={:.4f} reward={:.4f} mixed_groups={:.2%} KL={:.5f} clip={:.4f} grad_norm={:.4f}".format(
                    update, args.updates, row["train_mean_sentence_chrf"], row["train_mean_reward"],
                    row["train_mixed_group_rate"], row["train_reference_kl"], row["clip_fraction"], row["grad_norm"]), flush=True)
            if update % args.eval_every == 0 or update == args.updates:
                sync_device(device); t0 = time.perf_counter()
                metrics, prediction = evaluate(args, policy, scorer, dev_prompts, dev_refs, log_dir, update, device)
                sync_device(device); row["eval_seconds"] = time.perf_counter() - t0
                row.update(metrics); row["prediction_path"] = prediction
                last_metrics = metrics.copy()
                score = metrics["dev_chrf"]
                if baseline is None:
                    baseline = score
                improved = score > best
                row["is_best"] = int(improved)
                print("Dev Update {}: corpus_chrF={:.4f} mean_sentence_chrF={:.4f} delta_vs_SFT={:+.4f}".format(
                    update, score, metrics["dev_mean_sentence_chrf"], score-baseline), flush=True)
                if improved:
                    best, best_update, best_metrics = score, update, metrics.copy()
                    save_checkpoint(log_dir / "best.pt", policy, sft_args, args, update)
                if args.save_eval_checkpoints:
                    save_checkpoint(log_dir / "checkpoints" / "update_{:04d}.pt".format(update), policy, sft_args, args, update)
            row["elapsed_seconds"] = time.perf_counter() - start
            row["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024**2 if args.use_gpu else 0.0
            writer.writerow(row); f.flush()
    save_checkpoint(log_dir / "last.pt", policy, sft_args, args, args.updates)
    write_json(log_dir / "summary.json", {"algorithm": "GRPO-chrF", "baseline_dev_chrf": baseline,
        "best_update": best_update, "best_dev_metrics": best_metrics, "last_update": args.updates,
        "last_dev_metrics": last_metrics, "best_delta_vs_sft": best-baseline,
        "unique_train_indices_seen": len(seen_indices), "train_count": len(train_poems),
        "best_checkpoint": str(log_dir / "best.pt"), "last_checkpoint": str(log_dir / "last.pt"),
        "total_elapsed_seconds": time.perf_counter()-start})
    print("Best update: {}; Dev chrF: {:.4f}; delta vs SFT: {:+.4f}".format(best_update, best, best-baseline))
    return policy

def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft_checkpoint", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--sonnet_path", default="data/sonnets.txt")
    parser.add_argument("--dev_path", default="data/sonnets_held_out_dev.txt")
    parser.add_argument("--gold_path", default="data/TRUE_sonnets_held_out_dev.txt")
    parser.add_argument("--tokenizer_path", default=None)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--eval_seed", type=int, default=27182)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--prompts_per_batch", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--mini_batch_groups", type=int, default=1)
    parser.add_argument("--grpo_epochs", type=int, default=2)
    parser.add_argument("--actor_lr", type=float, default=1e-6)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_coef", type=float, default=0.003)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--score_batch_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Evaluation temperature; rollout uses T=1")
    parser.add_argument("--top_p", type=float, default=1.0,
                        help="Evaluation top-p; rollout uses top-p=1")
    parser.add_argument("--eval_samples_per_prompt", type=int, default=4)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--logprob_tolerance", type=float, default=0.03)
    parser.add_argument("--save_eval_checkpoints", action="store_true")
    args = parser.parse_args(argv)
    positive = [args.updates, args.prompts_per_batch, args.group_size,
                args.mini_batch_groups, args.grpo_epochs, args.max_new_tokens,
                args.score_batch_size, args.eval_samples_per_prompt, args.eval_every]
    if min(positive) < 1:
        parser.error("Updates, batch sizes, epochs and token limits must be positive")
    if args.group_size < 2 or args.mini_batch_groups > args.prompts_per_batch:
        parser.error("Require group_size >= 2 and mini_batch_groups <= prompts_per_batch")
    if not all(math.isfinite(v) for v in (args.actor_lr, args.clip_eps, args.kl_coef, args.max_grad_norm, args.temperature, args.top_p, args.logprob_tolerance)):
        parser.error("Floating-point arguments must be finite")
    if args.actor_lr <= 0 or args.max_grad_norm <= 0 or args.logprob_tolerance <= 0:
        parser.error("Learning rate, grad norm and logprob tolerance must be positive")
    if args.kl_coef < 0 or not 0 < args.clip_eps < 1:
        parser.error("KL coefficient must be nonnegative and clip epsilon in (0,1)")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid evaluation sampling parameters")
    if args.use_gpu and not torch.cuda.is_available():
        parser.error("--use_gpu requested but CUDA is unavailable")
    return args


if __name__ == "__main__":
    train(get_args())
