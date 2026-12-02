# position-schemes-lm

A small decoder-only transformer trained on TinyShakespeare and a synthetic key-value retrieval task, used to compare **position encoding schemes** and measure the efficiency gains of **grouped-query attention (GQA)** with a **KV cache**.

## Goals

1. Compare five position schemes under identical data, steps, and model size:
   - learned absolute
   - sinusoidal
   - RoPE
   - RoPE with position interpolation
   - RoPE with NTK-aware scaling
2. Measure how each scheme behaves:
   - perplexity by token position
   - key-value retrieval accuracy by key position and sequence length (including lengths beyond the training length of 256)
   - the "middle penalty" (accuracy drop when the key sits in the middle of the context)
3. Compare generation efficiency: no cache vs MHA cache vs GQA cache (speed, memory, perplexity).

## Team and ownership

| Part | Owner | Folders | Responsibility |
|------|-------|---------|----------------|
| A | Hajar | `data/`, `eval/`, `figures/` | Data, tokenizer, KV retrieval generator, evaluation, plots, error analysis |
| B | Hiba | `model/`, tests for the model | Attention, RMSNorm, SwiGLU, position schemes, GQA, correctness tests |
| C | Salma | `train/`, `notebooks/`, `model/kv_cache.py` | Training loop, experiment grid, KV cache, benchmark |

## Repository structure

```
position-schemes-lm/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.yaml          # model size, steps, LR, seed list, paths
├── data/                     # Person A
│   ├── tokenizer.py          # char-level or small BPE
│   ├── tinyshakespeare.py    # load + contiguous train/val split
│   └── kv_retrieval.py       # synthetic generator (controlled key position)
├── model/                    # Person B
│   ├── attention.py          # causal multi-head attention + GQA
│   ├── layers.py             # RMSNorm, SwiGLU
│   ├── positions.py          # learned, sinusoidal, RoPE, interpolation, NTK
│   ├── transformer.py        # decoder block + full model
│   └── kv_cache.py           # Person C
├── train/                    # Person C
│   ├── train.py              # AdamW, cross-entropy, LR schedule, checkpoints
│   ├── run_grid.py           # 5 schemes x 2-3 seeds
│   └── benchmark_cache.py    # no cache vs MHA vs GQA
├── eval/                     # Person A
│   ├── perplexity.py
│   ├── kv_accuracy.py
│   ├── stats.py              # 95% confidence intervals over seeds
│   ├── plots.py
│   ├── attention_maps.py
│   └── failed_examples.py
├── tests/
├── notebooks/
│   └── colab_grid.ipynb
├── results/                  # logs and JSON metrics (small files only)
├── figures/
└── report/
    ├── hajar_data_eval.md
    ├── hiba_model.md
    └── salma_training_cache.md
```

## Setup

```bash
git clone <repo-url>
cd position-schemes-lm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` should contain at least: `torch`, `numpy`, `matplotlib`, `pyyaml`, `tqdm`, `pytest`.


## Shared interfaces

Agree on these early so nobody is blocked:

- **Tokenizer:** `encode(text) -> list[int]`, `decode(ids) -> str`, `vocab_size`
- **Model:** `model(input_ids) -> logits` with shape `(batch, seq_len, vocab_size)`
- **Config keys:** `pos_scheme`, `n_heads`, `n_kv_heads`, `seq_len`, `seeds`

## Working rules

- One shared Git repo, one folder per part (`data/`, `model/`, `train/`), and one branch per person.
- Branch names: `person-hajar-data`, `person-hiba-model`, `person-salma-train`. Merge into `main` through pull requests.
- A single fixed seed list is stored in `configs/default.yaml`, so every condition is comparable.
- Do not commit checkpoints or raw datasets (see `.gitignore`).
- **Fallback if time is short:** use 1 seed and only three schemes: learned, sinusoidal, and RoPE.

## Timeline

| Step | A | B | C |
|------|---|---|---|
| 1. Data + attention | Data, tokenizer, splits | Attention and its tests | Repo, config, training skeleton |
| 2. Positions + training | KV generator, eval code | RoPE, learned, sinusoidal | Training loop, first pilot run |
| 3. Main experiment | Eval on all runs | Interpolation, NTK, GQA | Full grid on Colab |
| 4. Cache + analysis | Plots, attention maps, failed examples | Support C, extra tests | KV cache, GQA benchmark |
| 5. Report + demo | Assemble the report | Review the tests | Review the experiments |

## Report

Each person writes their own section in `report/`:

- **hajar:** dataset, evaluation protocol, results, error analysis
- **hiba:** architecture, position schemes, correctness tests
- **salma:** training setup, experiment protocol, KV cache and GQA

