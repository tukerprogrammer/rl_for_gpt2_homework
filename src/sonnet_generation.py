"""CS224N Sonnet Generation: supervised GPT-2 baseline.

Use the course's own GPT2Model and AdamW. No rhyme reward or RL.
Train and evaluate on dev by default; generate test submissions separately.
"""
import argparse
import csv
import json
import math
import random
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2Tokenizer

from datasets import SonnetsDataset
from models.gpt2 import GPT2Model
from optimizer import AdamW

TQDM_DISABLE = False
LOCAL_GPT2 = Path('/home/jing/models/gpt2')


def seed_everything(seed=11711):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


def add_arguments(args):
  # The supplied models/gpt2.py loads local GPT-2 small only.
  if args.model_size != 'gpt2':
    raise ValueError('The supplied models/gpt2.py supports GPT-2 small only.')
  args.d, args.l, args.num_heads = 768, 12, 12
  return args


def load_tokenizer(args):
  path = getattr(args, 'tokenizer_path', None)
  if not path:
    path = str(LOCAL_GPT2) if LOCAL_GPT2.is_dir() else 'gpt2'
  tokenizer = GPT2Tokenizer.from_pretrained(path, local_files_only=Path(path).is_dir())
  tokenizer.pad_token = tokenizer.eos_token
  tokenizer.padding_side = 'right'
  return tokenizer


class SonnetGPT(nn.Module):
  """GPT-2 with the original tied vocabulary projection."""

  def __init__(self, args):
    super().__init__()
    args = add_arguments(args)
    self.gpt = GPT2Model.from_pretrained(model=args.model_size, d=args.d,
                                        l=args.l, num_heads=args.num_heads)
    self.tokenizer = load_tokenizer(args)
    for param in self.gpt.parameters():
      param.requires_grad = True

  def forward(self, input_ids, attention_mask):
    # [B,T] -> [B,T,H] -> [B,T,V]; use every token, not just last_token.
    hidden = self.gpt(input_ids, attention_mask)['last_hidden_state']
    return self.gpt.hidden_state_to_token(hidden)

  def get_device(self):
    return next(self.gpt.parameters()).device

  @torch.no_grad()
  def generate(self, encoding, temperature=0.7, top_p=0.9, max_length=128):
    """Sample at most max_length NEW tokens; return IDs and full decoded poem.

    The input must be a single unpadded prompt. EOS and the GPT-2 context
    limit stop generation. No forced rhyme or line-count correction.
    """
    if temperature <= 0 or not 0 < top_p <= 1 or max_length < 1:
      raise ValueError('Require temperature > 0, 0 < top_p <= 1, max_length >= 1.')
    if encoding.ndim != 2 or encoding.size(0) != 1 or encoding.size(1) == 0:
      raise ValueError('Generation expects one non-empty, unpadded prompt.')
    self.eval()
    token_ids = encoding.to(self.get_device())
    context_limit = self.gpt.config.max_position_embeddings
    if token_ids.size(1) > context_limit:
      raise ValueError('Prompt exceeds GPT-2 context length.')
    for _ in range(min(max_length, context_limit - token_ids.size(1))):
      attention_mask = torch.ones_like(token_ids)
      logits = self(token_ids, attention_mask)[:, -1, :].float() / temperature
      probs = F.softmax(logits, dim=-1)
      sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
      cumulative = sorted_probs.cumsum(dim=-1)
      remove = cumulative > top_p
      # Keep the first token whose cumulative probability crosses top_p.
      remove[..., 1:] = remove[..., :-1].clone()
      remove[..., 0] = False
      filtered = sorted_probs.masked_fill(remove, 0.0)
      sampled_index = torch.multinomial(filtered, num_samples=1)
      sampled_token = sorted_indices.gather(-1, sampled_index)
      if sampled_token.item() == self.tokenizer.eos_token_id:
        break
      token_ids = torch.cat([token_ids, sampled_token], dim=1)
    full_text = self.tokenizer.decode(token_ids[0].tolist(),
                                      skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
    return token_ids, full_text


def next_token_loss(logits, token_ids, attention_mask):
  """Shift targets one step and ignore padding, but not genuine EOS tokens."""
  labels = token_ids[:, 1:].clone()
  labels.masked_fill_(attention_mask[:, 1:] == 0, -100)
  return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)),
                         labels.reshape(-1), ignore_index=-100)


def save_model(model, optimizer, args, filepath):
  # Save model weights only (no optimizer moments): a reusable SFT checkpoint.
  path = Path(filepath)
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save({'model': model.state_dict(), 'args': vars(args).copy()}, path)
  print(f'Saved SFT checkpoint: {path}')


METRIC_FIELDS = [
  'epoch', 'train_loss', 'train_perplexity', 'train_tokens',
  'epoch_train_seconds', 'cumulative_train_seconds', 'eval_seconds',
  'elapsed_seconds', 'dev_chrf', 'dev_14_line_rate', 'dev_14_line_count',
  'dev_count', 'dev_line_counts', 'is_best', 'prediction_path',
]


def write_json(path, data):
  with Path(path).open('w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
    f.write('\n')


def make_log_dir(args):
  # A new run never overwrites a previous run's CSV or generated poems.
  if args.log_dir:
    path = Path(args.log_dir)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
      raise ValueError(f'Log directory is not empty: {path}. Choose a new --log_dir.')
  else:
    name = Path(args.checkpoint_path).stem
    if args.generate_only:
      name += f'-generate-{args.split}'
    base = Path('logs') / name
    base.parent.mkdir(parents=True, exist_ok=True)
    path = base
    suffix = 1
    while True:
      try:
        path.mkdir()
        break
      except FileExistsError:
        suffix += 1
        path = base.with_name(f'{base.name}-{suffix:02d}')
  print(f'Experiment logs: {path}')
  return path


@contextmanager
def isolated_eval_rng(seed):
  """Give every validation the same seed, without changing training RNG."""
  python_state = random.getstate()
  numpy_state = np.random.get_state()
  cpu_state = torch.random.get_rng_state()
  cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
  try:
    seed_everything(seed)
    yield
  finally:
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(cpu_state)
    if cuda_states is not None:
      torch.cuda.set_rng_state_all(cuda_states)


def sync_device(device):
  if device.type == 'cuda':
    torch.cuda.synchronize(device)


def evaluate_epoch(args, model, log_dir, epoch):
  prediction_path = log_dir / 'predictions' / f'dev_epoch_{epoch:03d}.txt'
  eval_args = argparse.Namespace(**vars(args))
  eval_args.sonnet_out = str(prediction_path)
  was_training = model.training
  try:
    with isolated_eval_rng(args.seed):
      poems = generate_submission_sonnets(eval_args, model)
      metrics = evaluate_dev(eval_args, poems, model.tokenizer, return_metrics=True)
  finally:
    model.train(was_training)
  return metrics, prediction_path


def train(args):
  run_start = time.perf_counter()
  started_at = datetime.now(timezone.utc).isoformat()
  device = torch.device('cuda' if args.use_gpu else 'cpu')
  log_dir = make_log_dir(args)
  last_path = Path(args.checkpoint_path)
  best_path = last_path.with_name(f'{last_path.stem}-best{last_path.suffix}')
  for path in (last_path, best_path):
    if path.exists():
      print(f'WARNING: existing checkpoint will be replaced: {path}')
  model = SonnetGPT(args).to(device)
  dataset = SonnetsDataset(args.sonnet_path, tokenizer=model.tokenizer,
                           append_eos=True)
  if len(dataset) == 0:
    raise ValueError('Empty training set.')
  loader = DataLoader(dataset, shuffle=True, batch_size=args.batch_size,
                      collate_fn=dataset.collate_fn)
  optimizer = AdamW(model.parameters(), lr=args.lr)
  write_json(log_dir / 'config.json', {
    'args': vars(args).copy(), 'started_at_utc': started_at,
    'device': str(device), 'train_sonnets': len(dataset),
    'best_metric': args.best_metric,
    'best_tie_breaker': 'dev_14_line_rate' if args.best_metric == 'chrf' else 'dev_chrf',
    'last_checkpoint': str(last_path), 'best_checkpoint': str(best_path),
    'torch_version': str(torch.__version__),
    'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
    'dev_14_line_rate_unit': 'fraction_0_to_1',
  })
  print(f'Training on {len(dataset)} sonnets; device={device}')
  best_key, best_epoch, best_metrics = None, None, None
  cumulative_train = 0.0
  final_metrics = None
  with (log_dir / 'training_metrics.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
    writer.writeheader()
    f.flush()
    for epoch in range(1, args.epochs + 1):
      sync_device(device)
      epoch_start = time.perf_counter()
      model.train()
      total_loss, total_tokens = 0.0, 0
      for batch in tqdm(loader, desc=f'train-{epoch}', disable=TQDM_DISABLE):
        ids = batch['token_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        optimizer.zero_grad()
        logits = model(ids, mask)
        loss = next_token_loss(logits, ids, mask)
        loss.backward()
        optimizer.step()
        n = int(mask[:, 1:].sum().item())
        total_loss += loss.item() * n
        total_tokens += n
      sync_device(device)
      train_seconds = time.perf_counter() - epoch_start
      cumulative_train += train_seconds
      mean_loss = total_loss / total_tokens
      perplexity = math.exp(mean_loss)
      print(f'Epoch {epoch}/{args.epochs}: train loss={mean_loss:.4f}, '
            f'train perplexity={perplexity:.4f}, train seconds={train_seconds:.2f}')
      row = {
        'epoch': epoch, 'train_loss': mean_loss, 'train_perplexity': perplexity,
        'train_tokens': total_tokens, 'epoch_train_seconds': train_seconds,
        'cumulative_train_seconds': cumulative_train,
      }
      # The final epoch is always evaluated, even when not divisible by eval_every.
      if epoch % args.eval_every == 0 or epoch == args.epochs:
        del logits, loss  # Release last batch's large vocabulary tensor before sampling.
        sync_device(device)
        eval_start = time.perf_counter()
        metrics, prediction_path = evaluate_epoch(args, model, log_dir, epoch)
        sync_device(device)
        row['eval_seconds'] = time.perf_counter() - eval_start
        final_metrics = metrics
        key = ((metrics['dev_chrf'], metrics['dev_14_line_rate'])
               if args.best_metric == 'chrf'
               else (metrics['dev_14_line_rate'], metrics['dev_chrf']))
        is_best = best_key is None or key > best_key
        if is_best:
          best_key, best_epoch, best_metrics = key, epoch, metrics.copy()
          save_model(model, optimizer, args, best_path)
          print(f'New best checkpoint at epoch {epoch} ({args.best_metric})')
        if args.save_eval_checkpoints:
          save_model(model, optimizer, args,
                     log_dir / 'checkpoints' / f'epoch_{epoch:03d}.pt')
        row.update(metrics)
        row['dev_line_counts'] = json.dumps(metrics['dev_line_counts'])
        row['is_best'] = int(is_best)
        row['prediction_path'] = str(prediction_path)
        if epoch == args.epochs:
          out = Path(args.sonnet_out)
          out.parent.mkdir(parents=True, exist_ok=True)
          if out.resolve() != prediction_path.resolve():
            shutil.copyfile(prediction_path, out)
          print(f'Final dev predictions: {out}')
      row['elapsed_seconds'] = time.perf_counter() - run_start
      writer.writerow(row)
      f.flush()
  save_model(model, optimizer, args, last_path)
  elapsed = time.perf_counter() - run_start
  write_json(log_dir / 'summary.json', {
    'best_epoch': best_epoch, 'best_metric': args.best_metric,
    'best_dev_metrics': best_metrics, 'last_epoch': args.epochs,
    'last_dev_metrics': final_metrics, 'best_checkpoint': str(best_path),
    'last_checkpoint': str(last_path), 'total_train_seconds': cumulative_train,
    'total_elapsed_seconds': elapsed,
    'finished_at_utc': datetime.now(timezone.utc).isoformat(),
  })
  print(f'Best epoch: {best_epoch}; total elapsed seconds: {elapsed:.2f}')
  print(f'Training metrics: {log_dir / "training_metrics.csv"}')
  return model


def load_checkpoint(args):
  # Load only a checkpoint you created/trust. Legacy course files may contain
  # argparse.Namespace and RNG objects, so weights_only=False is deliberate.
  saved = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)
  saved_args = saved['args']
  model_args = argparse.Namespace(**saved_args) if isinstance(saved_args, dict) else saved_args
  if args.tokenizer_path:
    model_args.tokenizer_path = args.tokenizer_path
  model = SonnetGPT(model_args)
  model.load_state_dict(saved['model'])
  return model.to('cuda' if args.use_gpu else 'cpu')


@torch.no_grad()
def generate_submission_sonnets(args, model=None):
  if model is None:
    model = load_checkpoint(args)
  model.eval()
  dataset = SonnetsDataset(args.held_out_sonnet_path, tokenizer=model.tokenizer)
  if not len(dataset):
    raise ValueError('Empty held-out set.')
  generated = []
  for sonnet_id, prompt in tqdm(dataset, desc=f'generate-{args.split}',
                               disable=TQDM_DISABLE):
    if len([line for line in prompt.splitlines() if line.strip()]) != 3:
      raise ValueError(f'Prompt {sonnet_id} must have three non-empty lines.')
    # A newline conditions generation on the beginning of line 4.
    prefix = prompt.rstrip() + '\n'
    encoding = model.tokenizer(prefix, return_tensors='pt', add_special_tokens=False)
    _, full_text = model.generate(encoding['input_ids'], temperature=args.temperature,
                                  top_p=args.top_p, max_length=args.max_new_tokens)
    if not full_text.startswith(prefix):
      raise ValueError(f'Generated text did not preserve prompt {sonnet_id}.')
    generated.append((sonnet_id, full_text.rstrip()))
    print(f'\n{sonnet_id}\n{full_text.rstrip()}\n')
  out = Path(args.sonnet_out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open('w', encoding='utf-8') as f:
    f.write('--Generated Sonnets--\n\n')
    for sonnet_id, poem in generated:
      f.write(f'\n{sonnet_id}\n{poem}\n\n')
  print(f'Generated {len(generated)} sonnets: {out}')
  return [poem for _, poem in generated]


def evaluate_dev(args, generated, tokenizer, return_metrics=False):
  """Official-style full-poem corpus chrF, plus descriptive structure rate."""
  from sacrebleu.metrics import CHRF
  prompts = SonnetsDataset(args.held_out_sonnet_path, tokenizer=tokenizer)
  gold = SonnetsDataset(args.gold_path, tokenizer=tokenizer)
  if not len(generated) == len(gold) == len(prompts):
    raise ValueError('Dev predictions, prompts and references have unequal counts.')
  for i, ((_, prompt), (_, reference)) in enumerate(zip(prompts, gold)):
    if reference.splitlines()[:3] != prompt.splitlines():
      raise ValueError(f'Dev prompt/reference mismatch at index {i}.')
  references = [text for _, text in gold]
  score = CHRF().corpus_score(generated, [references]).score
  line_counts = [sum(bool(line.strip()) for line in poem.splitlines()) for poem in generated]
  exact = sum(n == 14 for n in line_counts)
  print(f'Dev chrF: {score:.4f}')
  print(f'Dev 14-line rate: {exact}/{len(generated)} ({100 * exact / len(generated):.2f}%)')
  print(f'Dev line counts: {line_counts}')
  if return_metrics:
    return {'dev_chrf': float(score), 'dev_14_line_rate': exact / len(generated),
            'dev_14_line_count': exact, 'dev_count': len(generated),
            'dev_line_counts': line_counts}
  return score


def generate_only(args):
  start = time.perf_counter()
  log_dir = make_log_dir(args)
  model = load_checkpoint(args)
  seed_everything(args.seed)
  poems = generate_submission_sonnets(args, model)
  metrics = (evaluate_dev(args, poems, model.tokenizer, return_metrics=True)
             if args.split == 'dev' else {})
  snapshot = log_dir / 'generated_sonnets.txt'
  if Path(args.sonnet_out).resolve() != snapshot.resolve():
    shutil.copyfile(args.sonnet_out, snapshot)
  write_json(log_dir / 'config.json', {'args': vars(args).copy()})
  write_json(log_dir / 'summary.json', {
    **metrics, 'checkpoint_path': args.checkpoint_path,
    'prediction_path': str(snapshot), 'total_elapsed_seconds': time.perf_counter() - start,
  })
  if metrics:
    row = dict(metrics)
    row['dev_line_counts'] = json.dumps(row['dev_line_counts'])
    row['prediction_path'] = str(snapshot)
    row['elapsed_seconds'] = time.perf_counter() - start
    with (log_dir / 'generation_metrics.csv').open('w', newline='', encoding='utf-8') as f:
      writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
      writer.writeheader()
      writer.writerow(row)


def get_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('--sonnet_path', default='data/sonnets.txt')
  parser.add_argument('--held_out_sonnet_path', default=None)
  parser.add_argument('--sonnet_out', default=None)
  parser.add_argument('--seed', type=int, default=11711)
  parser.add_argument('--epochs', type=int, default=10)
  parser.add_argument('--use_gpu', action='store_true')
  parser.add_argument('--temperature', type=float, default=1.2)
  parser.add_argument('--top_p', type=float, default=0.9)
  parser.add_argument('--batch_size', type=int, default=8)
  parser.add_argument('--lr', type=float, default=1e-5)
  parser.add_argument('--model_size', choices=['gpt2'], default='gpt2')
  parser.add_argument('--tokenizer_path', default=None)
  parser.add_argument('--checkpoint_path', default='checkpoints/sonnet-sft-baseline.pt')
  parser.add_argument('--max_new_tokens', type=int, default=128)
  parser.add_argument('--split', choices=['dev', 'test'], default='dev')
  parser.add_argument('--gold_path', default='data/TRUE_sonnets_held_out_dev.txt')
  parser.add_argument('--generate_only', action='store_true')
  parser.add_argument('--eval_every', type=int, default=5,
                      help='Evaluate dev every N epochs and always at the final epoch.')
  parser.add_argument('--log_dir', default=None,
                      help='New or empty experiment directory; default is unique logs/<checkpoint stem>.')
  parser.add_argument('--best_metric', choices=['chrf', 'line_rate'], default='chrf',
                      help='Metric to maximize when choosing the best dev checkpoint.')
  parser.add_argument('--save_eval_checkpoints', action='store_true',
                      help='Additionally keep a weights-only checkpoint at every dev evaluation.')
  args = parser.parse_args()
  if args.eval_every < 1:
    parser.error('eval_every must be positive')
  if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
    parser.error('epochs, batch_size and lr must be positive')
  if args.temperature <= 0 or not 0 < args.top_p <= 1 or args.max_new_tokens < 1:
    parser.error('Invalid generation parameters')
  if args.use_gpu and not torch.cuda.is_available():
    parser.error('--use_gpu requested but CUDA is unavailable')
  if args.split == 'test' and not args.generate_only:
    parser.error('Test is submission-only; use --generate_only --split test')
  if args.held_out_sonnet_path is None:
    args.held_out_sonnet_path = ('data/sonnets_held_out_dev.txt' if args.split == 'dev'
                                else 'data/sonnets_held_out.txt')
  if args.sonnet_out is None:
    args.sonnet_out = ('predictions/generated_sonnets_dev.txt' if args.split == 'dev'
                       else 'predictions/generated_sonnets.txt')
  if args.split == 'dev' and not Path(args.gold_path).is_file():
    parser.error(f'Dev reference file missing: {args.gold_path}')
  return args


if __name__ == '__main__':
  args = get_args()
  seed_everything(args.seed)
  if args.generate_only:
    generate_only(args)
  else:
    train(args)
