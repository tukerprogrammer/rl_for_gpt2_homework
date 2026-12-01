import csv
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import sonnet_grpo_chrf as grpo


class ToyScorer:
    # Test fixture only: NOT a chrF implementation. Production imports SacreBLEU.
    def sentence_score(self, hypothesis, references):
        return types.SimpleNamespace(score=100.0 if hypothesis == references[0] else 25.0 + min(len(hypothesis), 30))

    def corpus_score(self, hypotheses, references):
        return types.SimpleNamespace(score=sum(self.sentence_score(h, [r]).score for h, r in zip(hypotheses, references[0])) / len(hypotheses))


class ToyTokenizer:
    eos_token_id = 0
    chars = '\na bcdXYZ'

    def __call__(self, text, **kwargs):
        return {'input_ids': torch.tensor([[self.chars.index(c)+1 for c in text]])}

    def decode(self, ids, **kwargs):
        return ''.join(self.chars[x-1] for x in ids if x)


class ToyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 5)
        self.head = nn.Linear(5, 10)
        self.config = types.SimpleNamespace(max_position_embeddings=32)

    def forward(self, ids, mask):
        return {'last_hidden_state': self.embedding(ids)}

    def hidden_state_to_token(self, hidden):
        return self.head(hidden)


class ToyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt = ToyGPT()
        self.tokenizer = ToyTokenizer()

    def generate(self, encoding, **kwargs):
        return encoding, self.tokenizer.decode(encoding[0].tolist()) + 'X'


class ToyDataset:
    def __init__(self, path, tokenizer=None):
        self.items = json.loads(Path(path).read_text())

    def __iter__(self):
        return iter(enumerate(self.items))


class TestGRPOChrF(unittest.TestCase):
    def test_reward(self):
        self.assertEqual(grpo.chrf_reward(ToyScorer(), 'a', 'a'), 1.0)
        self.assertAlmostEqual(grpo.chrf_reward(ToyScorer(), 'a', 'b'), .26)

    def test_sacrebleu_reward(self):
        try:
            from sacrebleu.metrics import CHRF
        except ImportError:
            self.skipTest('SacreBLEU not installed in test environment')
        scorer = CHRF()
        self.assertAlmostEqual(grpo.chrf_reward(scorer, 'a full sonnet line', 'a full sonnet line'), 1.0)
        self.assertEqual(grpo.chrf_reward(scorer, 'abc', 'XYZ'), 0.0)

    def test_group_advantage(self):
        samples = [types.SimpleNamespace(group_id=g, reward=r) for g, rs in enumerate([[.2,.4],[.5,.5]]) for r in rs]
        stats = grpo.group_relative_advantages(samples, 2)
        self.assertAlmostEqual(samples[0].advantage, -1., places=5)
        self.assertAlmostEqual(samples[1].advantage, 1., places=5)
        self.assertEqual(samples[2].advantage, 0.)
        self.assertEqual(stats['train_zero_variance_group_rate'], .5)

    def test_split_guard(self):
        self.assertEqual(grpo.prepare_data(['a\nb\nc\nX'], ['b\nc\nd'], ['b\nc\nd\nY']), ['a\nb\nc'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            grpo.prepare_data(['a\nb\nc\nX'], ['a\nb\nc'], ['a\nb\nc\nY'])
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            grpo.prepare_data(['a\nb\nc\nX'], ['b\nc\nd'], ['c\nb\nd\nY'])

    def test_prompt_cycler(self):
        cycler = grpo.PromptCycler(8, 1)
        self.assertEqual(len(set(cycler.next(4) + cycler.next(4))), 8)

    def test_rollout_reference_binding_and_logprob(self):
        torch.manual_seed(11)
        model = ToyPolicy().eval()
        args = grpo.get_args(['--sft_checkpoint','dummy','--log_dir','dummy','--group_size','2','--max_new_tokens','3','--score_batch_size','1'])
        calls = []
        class Spy(ToyScorer):
            def sentence_score(self, h, r):
                calls.append(r[0])
                return super().sentence_score(h, r)
        prompts = ['a\nb\nc','b\nc\nd']
        refs = [p+'\nX' for p in prompts]
        completions = grpo.collect_group_rollouts(model, prompts, refs, Spy(), args, torch.device('cpu'))
        self.assertEqual(calls, [refs[0],refs[0],refs[1],refs[1]])
        err, kl, _ = grpo.prepare_grpo_rollouts(model, model, completions, args, torch.device('cpu'))
        self.assertLess(err, 1e-5)
        self.assertAlmostEqual(kl, 0., places=6)
        self.assertTrue(all(c.n_actions == len(c.old_logp) for c in completions))

    def test_loss_gradient_direction(self):
        args = types.SimpleNamespace(clip_eps=.2, kl_coef=0.)
        c = types.SimpleNamespace(old_logp=torch.tensor([-2.]), ref_logp=torch.tensor([-2.]), advantage=1.)
        new = torch.tensor([-2.], requires_grad=True)
        loss, _ = grpo.compute_grpo_loss([new], [c], args)
        loss.backward()
        self.assertLess(new.grad.item(), 0.)
        c.advantage = -1.
        new = torch.tensor([-2.], requires_grad=True)
        loss, _ = grpo.compute_grpo_loss([new], [c], args)
        loss.backward()
        self.assertGreater(new.grad.item(), 0.)

    def test_end_to_end_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, dev, gold = [root / name for name in ['train','dev','gold']]
            for path, items in [(train,['a\nb\nc\nX','b\nc\nd\nY']), (dev,['c\nd\na']), (gold,['c\nd\na\nZ'])]:
                path.write_text(json.dumps(items))
            ckpt = root / 'sft.pt'
            model = ToyPolicy()
            torch.save({'model': model.state_dict(), 'args': {}}, ckpt)
            def load_checkpoint(args):
                m = ToyPolicy()
                m.load_state_dict(torch.load(args.checkpoint_path, weights_only=False)['model'])
                return m
            modules = {'datasets':types.SimpleNamespace(SonnetsDataset=ToyDataset),
                       'sonnet_generation':types.SimpleNamespace(load_checkpoint=load_checkpoint),
                       'sacrebleu':types.ModuleType('sacrebleu'),
                       'sacrebleu.metrics':types.SimpleNamespace(CHRF=ToyScorer)}
            out = root / 'log'
            args = grpo.get_args(['--sft_checkpoint',str(ckpt),'--log_dir',str(out),
                '--sonnet_path',str(train),'--dev_path',str(dev),'--gold_path',str(gold),
                '--updates','2','--prompts_per_batch','2','--group_size','2','--mini_batch_groups','2',
                '--score_batch_size','1','--grpo_epochs','1','--max_new_tokens','3','--eval_every','1',
                '--eval_samples_per_prompt','2','--save_eval_checkpoints'])
            with patch.dict(sys.modules, modules):
                grpo.train(args)
            with (out/'training_metrics.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['update'] for r in rows], ['0','1','2'])
            self.assertEqual(rows[1]['optimizer_steps'], '1')
            self.assertEqual(rows[2]['train_completions'], '4')
            with (out/'training_rollouts.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            self.assertTrue((out/'best.pt').exists())
            self.assertTrue((out/'last.pt').exists())
            self.assertTrue((out/'checkpoints/update_0002.pt').exists())
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['unique_train_indices_seen'], 2)
            self.assertEqual(summary['last_update'], 2)


if __name__ == '__main__':
    unittest.main()
