# CS224N Default Final Project — GPT-2 Sonnet Generation and RL Alignment

This project extends the Stanford CS224N GPT-2 Default Final Project. It includes GPT-2 implementation and supervised fine-tuning (SFT), with optional reinforcement-learning extensions for **14-line sonnet generation** using **PPO** and **GRPO**. Both RL experiments use **chrF** as the task reward.

The repository may also include the original **SST / CFIMDB sentiment classification** and **Quora paraphrase detection** tasks. The PPO/GRPO workflows described below focus on sonnet generation.

> **Important:** The original CS224N starter code, dataset files, pretrained GPT-2 weights, and a trained SFT checkpoint are required. They are not included in this README.

## 1. Environment setup

The included `setup.sh` contains:

```bash
conda env create -f env.yml
conda activate cs224n_dfp
```

From the project root, the more reliable interactive setup is:

```bash
conda env create -f env.yml
conda activate cs224n_dfp
```

**Prerequisites:** Conda, Python/CUDA support matching `env.yml`, and an NVIDIA GPU for the provided `--use_gpu` training commands. Make sure `env.yml` is present; it was referenced by `setup.sh` but was not among the files supplied for this README.

A shell script does not usually activate a Conda environment in the **calling terminal**. If you run `bash setup.sh`, activate the environment again afterward:

```bash
conda activate cs224n_dfp
```

Verify the installation:

```bash
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python3 -c "import numpy, sacrebleu, transformers; print('Core packages available')"
```

If SacreBLEU is missing, install it **inside the active environment** (subject to your course's dependency/version requirements):

```bash
python3 -m pip install sacrebleu
```

## 2. Download pretrained GPT-2 Small weights

The code uses **GPT-2 Small** (`openai-community/gpt2`, also known as `gpt2` on Hugging Face). The original model and tokenizer files must be available locally.

**Recommended absolute path for the WSL/Linux environment used in this project:**

```text
/home/jing/models/gpt2
```

This is a **Linux absolute path**. `\models\gpt2` is not the same path in WSL. If your installation specifically uses `/models/gpt2` instead, substitute `/models/gpt2` everywhere in the following commands.

### Option A — Download with Hugging Face CLI (internet-connected machine)

```bash
python3 -m pip install -U huggingface_hub
mkdir -p /home/jing/models/gpt2

hf download openai-community/gpt2 \
  config.json pytorch_model.bin vocab.json merges.txt \
  tokenizer.json tokenizer_config.json \
  --local-dir /home/jing/models/gpt2
```

If your installed `huggingface_hub` release provides the older `huggingface-cli` command instead, consult the version-matched CLI documentation or use the Python alternative below.

### Option B — Download using Python

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openai-community/gpt2",
    local_dir="/home/jing/models/gpt2",
    allow_patterns=[
        "config.json", "pytorch_model.bin",
        "vocab.json", "merges.txt",
        "tokenizer.json", "tokenizer_config.json",
    ],
)
```

If the WSL machine cannot access Hugging Face, download on an internet-connected computer and copy the **entire required set of files** to the WSL folder. For a Windows-hosted WSL distribution, you can access WSL files from Windows Explorer through `\\wsl$\` (using your distro name).

Expected key files:

```text
/home/jing/models/gpt2/
├── config.json
├── pytorch_model.bin
├── vocab.json
├── merges.txt
├── tokenizer.json
└── tokenizer_config.json
```

The `pytorch_model.bin` file is important for compatibility with the existing GPT-2 loader. Do not confuse the **base pretrained weights** with the **project's trained SFT checkpoint** (`*.pt`).

### Use local weights without accessing the network

Run these commands **in each new terminal session** before starting the project:

```bash
export GPT2_MODEL_PATH=/home/jing/models/gpt2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

For source code that loads a model or tokenizer by name, ensure it actually reads `GPT2_MODEL_PATH`. For example:

```python
import os
from transformers import GPT2Tokenizer

GPT2_MODEL_PATH = os.environ.get("GPT2_MODEL_PATH", "gpt2")
tokenizer = GPT2Tokenizer.from_pretrained(
    GPT2_MODEL_PATH, local_files_only=True
)
```

For the course's custom GPT-2 model, use the same path as the source argument to its `from_pretrained` method, e.g.:

```python
model = GPT2Model.from_pretrained(model=GPT2_MODEL_PATH)
```

**Note:** Exporting an environment variable by itself does **not** redirect a hard-coded `from_pretrained("gpt2")` call. The project code needs to use that variable. `classifier_completed.py` is an example of code already adapted for `GPT2_MODEL_PATH`; other scripts should be checked separately.

Verify your local files:

```bash
python3 - <<'PY'
import os
from transformers import GPT2Tokenizer, GPT2Model

path = os.environ["GPT2_MODEL_PATH"]
tok = GPT2Tokenizer.from_pretrained(path, local_files_only=True)
model = GPT2Model.from_pretrained(path, local_files_only=True)
print("Model loaded locally:", path)
print("Vocabulary size:", len(tok))
print("Model hidden size:", model.config.n_embd)
PY
```

Hugging Face model: https://huggingface.co/openai-community/gpt2

## 3. Expected project layout

The essential files should be placed in the repository root as follows (some files depend on the version of the course starter project):

```text
cs224n_gpt/
├── setup.sh
├── env.yml
├── README.md
├── models/
│   └── gpt2.py
├── modules/
│   ├── attention.py
│   └── gpt2_layer.py
├── datasets.py
├── sonnet_generation.py
├── sonnet_grpo_chrf.py
├── sonnet_ppo_chrf.py
├── test_sonnet_grpo_chrf.py          # optional but recommended
├── test_sonnet_ppo_chrf.py           # optional but recommended
├── classifier.py                    # original sentiment task (if included)
├── data/
│   ├── sonnets.txt
│   ├── sonnets_held_out_dev.txt
│   └── TRUE_sonnets_held_out_dev.txt
├── checkpoints/
│   └── sonnet-sft-full3631-30epochs-lr1e5-tem1d0-best.pt
└── logs/
```

The absolute Hugging Face weight directory (`/home/jing/models/gpt2`) is **separate from** the repository's `models/` Python package. Do not place downloaded tokenizer/model binaries inside `models/gpt2.py`.

**Data:** The sonnet training file is expected to contain a numbered corpus in the format parsed by `datasets.SonnetsDataset`. The first **three lines** of each poem are used as the generation prompt; the model generates the continuation. The actual training set size depends on your version of `data/sonnets.txt` (the extended experimental corpus contains 3,631 training sonnets). Keep evaluation prompts and gold references separate from the training corpus.

## 4. Run the original SFT baseline

**Run SFT before PPO/GRPO.** The RL code starts from an existing SFT checkpoint and does not replace the initial supervised training phase.

Use the `sonnet_generation.py` in your course project to train or evaluate the baseline:

```bash
python3 sonnet_generation.py --help
```

Follow the options supported by **your local version** of that script. The PPO/GRPO examples below expect the checkpoint:

```text
checkpoints/sonnet-sft-full3631-30epochs-lr1e5-tem1d0-best.pt
```

If your SFT checkpoint has a different name, change `--sft_checkpoint` accordingly. Do **not** assume a checkpoint exists just because its name appears in this README.

Recommended experimental baseline: compare **the same SFT checkpoint**, data split, sampling settings, and evaluation seed with PPO and GRPO. Record the SFT development chrF before RL.

## 5. Run GRPO (chrF reward)

GRPO uses group-relative advantages **without an additional value/critic model**. The training reward is the SacreBLEU **sentence chrF** score of the *full generated poem* against the matching training poem, divided by 100.

### Quick smoke test

```bash
python3 -m unittest -v test_sonnet_grpo_chrf
```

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

For a longer experiment, use a **fresh** `--log_dir`, `--updates 100`, and `--eval_every 10`. The reference policy remains frozen. Dev data is used for evaluation and checkpoint selection, **not** as training reward.

See `README_GRPO_CHRF.md` for detailed algorithm and logging notes.

## 6. Run PPO (chrF reward)

PPO uses a policy with an added **value head (critic)**. It applies clipped policy updates, a value loss, and a sampled reference-KL penalty. It uses the same chrF reward definition as GRPO.

### Quick smoke test

```bash
python3 -m unittest -v test_sonnet_ppo_chrf
```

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

For a longer experiment, change to `--updates 100`, `--eval_every 10`, and a fresh log directory (for example, `logs/ppo-chrf-full3631-lr1e6-u100`). PPO has an additional critic, so the same generated-sample budget does not imply the same computation cost as GRPO.

See `README_PPO_CHRF.md` for complete algorithm and logging notes.

## 7. Experimental Results

We evaluate SFT, PPO, and GRPO for GPT-2 sonnet generation using **development-set chrF** (higher is better). The figures below summarize the observed results; these are experiment-specific scores, not guarantees that one algorithm always outperforms another.

### 7.1 SFT vs. PPO vs. GRPO

![SFT, PPO, and GRPO development-set chrF comparison](result/sft_ppo_grpo_comparison.png)

| Method | Best development-set chrF | Change vs. SFT |
|---|---:|---:|
| SFT baseline | 43.44 | — |
| PPO | 43.61 | +0.17 |
| GRPO (group size G = 8) | **44.13** | **+0.69** |

Both reinforcement-learning approaches improved the best observed development-set chrF relative to the SFT baseline in these runs. GRPO (G = 8) achieved the highest score of the three. These are small absolute differences on a limited evaluation set, so additional runs and held-out evaluation are needed to assess robustness.

### 7.2 GRPO group-size ablation

![GRPO development-set chrF across training updates for group sizes 4, 8, and 12](result/grpo_group_size_ablation.png)

The plot compares **G = 4, 8, and 12** across **0–100 training updates**, with the horizontal dotted line showing the SFT baseline. In this experiment, **G = 8** reached the highest observed development-set chrF (approximately **44.13**), whereas **G = 4** showed smaller, less consistent gains. **G = 12** also improved over SFT but did not surpass the best G = 8 checkpoint.

Because group size changes the number of sampled responses per update (and therefore compute use), these curves are an ablation over group size, not necessarily a compute-matched comparison. A stronger study would hold the total rollout budget fixed and repeat runs with multiple seeds.

