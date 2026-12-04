<div align="center">

# ResumeGPT
### A tiny Transformer. A personal corpus. An inspectable experiment.

Train a word-level language model from scratch on local resume text, then explore how it continues a prompt.

[![Tests](https://github.com/malliknas/resumegpt/actions/workflows/tests.yml/badge.svg)](https://github.com/malliknas/resumegpt/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow 2.19](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Experiment controls](#experiment-controls) · [Results](#results) · [Credits](#credits)

</div>

## Why this project?

ResumeGPT is a hands-on lab for understanding next-token prediction. It takes a small text file through vocabulary building, training, saved experiments, and text generation. Everything runs locally after the dependencies are installed; no API key or pretrained weights are required.

This is an educational model. A single resume provides too little language variety for a dependable assistant. Generated text can repeat phrases or invent experience, so review every output before using it.

## What this version adds

The starting point was the `ResumeGPT-main.zip` notebook. This version turns that experiment into a reusable Python project with several substantive changes:

| Area | Implementation in this repository |
| --- | --- |
| Attention | A causal mask prevents a position from reading later tokens during training. |
| Evaluation | The raw token stream is split **before** windows are created; the vocabulary is fitted only on the training partition. |
| Model size | Each attention head uses `embedding_dim / heads` dimensions. The output vocabulary matches the fitted vocabulary. |
| Inference | Variable-length prompts use their actual tokens, without introducing padding absent from training. |
| Sampling | Temperature, top-k filtering, a recent-token repetition penalty, and a random seed are configurable. |
| Saved runs | A registered positional layer supports `.keras` reloads; the vocabulary is JSON instead of pickle. |
| Repeatability | Every run records hyperparameters, the corpus hash, metrics, loss curves, and training history. |
| Public examples | A fictional resume replaces the original author's personal data and saved outputs. |
| Verification | Tests check causal behavior, serialization, split boundaries, tokenization, and sampling. |

## Quick start

Use **Python 3.11**. Run these commands in the repository root.

```bash
git clone https://github.com/malliknas/resumegpt.git
cd resumegpt
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and train on the included fictional resume:

```bash
python -m pip install -r requirements.txt
python -m resumegpt train --data data/sample_resume.txt --output artifacts/demo
python -m resumegpt generate --run artifacts/demo --prompt "My skills include" --tokens 40
```

For a smaller, one-epoch pipeline check:

```bash
python -m resumegpt train --epochs 1 --context 16 --embedding-dim 16 --ff-dim 32 --blocks 1 --output artifacts/smoke
python -m resumegpt generate --run artifacts/smoke --prompt "My skills include" --tokens 10 --top-k 5
```

The pipeline check verifies execution, not output quality. Choose a fresh `--output` directory for each run; existing experiments are protected against accidental overwrites.

## Use your own resume

1. Export the text you want to train on into a UTF-8 `.txt` file.
2. Place it at `data/private/resume.txt` (this folder is ignored by Git).
3. Remove contact details or other information you do not want the model to reproduce.
4. Run a new experiment:

```bash
python -m resumegpt train --data data/private/resume.txt --output artifacts/personal --epochs 20
python -m resumegpt generate --run artifacts/personal --prompt "I worked at" --temperature 0.7 --top-k 10
```

Both corpus partitions need more tokens than `--context`. If the corpus is too short, reduce the context or add meaningful text. Tokens absent from the training vocabulary become `<unk>`; check `validation_unknown_fraction` in the metrics before interpreting a score.

Private data and run artifacts stay local unless you explicitly share them. A trained model can memorize its training data.

## How it works

```mermaid
flowchart LR
    A[UTF-8 text] --> B[Tokenize and split corpus]
    B --> C[Fit vocabulary on train only]
    C --> D[Separate shifted windows]
    D --> E[Token embeddings + positions]
    E --> F[Causal attention + feed-forward blocks]
    F --> G[Next-token logits]
    G --> H[Cross-entropy training]
    H --> I[Saved experiment]
    I --> J[Prompt + controlled sampling]
```

Training pairs shift each window by one token. For input `my skills include python`, the target is the following four tokens in the corpus. At each position the causal mask restricts attention to the available prefix.

The model uses sinusoidal position encodings, residual connections, layer normalization, and dropout. A vocabulary projection produces logits, which feed a sparse cross-entropy objective. Early stopping restores the weights with the lowest validation loss.

The held-out partition occupies the final 20% of the token stream by default. Windows overlap within a partition, but never cross its boundary. This avoids shared source positions across train and validation; repeated wording can still appear in both. A single-document split is a diagnostic check, not evidence of general language ability.

| Default setting | Value |
| --- | --- |
| Context | 64 tokens |
| Maximum vocabulary | 1,200 tokens, including `<unk>` |
| Embedding / attention heads | 96 / 2 |
| Transformer blocks / feed-forward width | 2 / 384 |
| Dropout | 0.25 |
| Batch size / maximum epochs | 8 / 20 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.01 |
| Early stopping | Validation loss, patience 3 |

## Experiment controls

```bash
python -m resumegpt generate --run artifacts/demo --prompt "My projects include" --temperature 0.7 --top-k 10 --repetition-penalty 1.2 --seed 42
```

| Control | Effect |
| --- | --- |
| `--temperature` | Positive values below 1 sharpen the distribution; values above 1 flatten it. |
| `--top-k` | Samples among the k highest scoring eligible tokens; `0` disables this filter. |
| `--repetition-penalty` | Values above 1 reduce scores for tokens in the last 20 positions. |
| `--seed` | Controls sampling and training randomness. Exact results can vary across hardware and library versions. |
| `--tokens` | Number of tokens to append. |

Use `python -m resumegpt train --help` or `python -m resumegpt generate --help` for all options. Prompts must contain at least one known training token.

## Results

Measured example results and an actual training curve are recorded in [the example run report](docs/example-run.md). They are specific to the included fictional corpus and documented configuration. No output or metric from the source article is presented as a result from this implementation.

![Example training curves](docs/training_history.png)

A saved run contains:

```text
artifacts/demo/
  model.keras             # model configuration and learned weights
  vocabulary.json         # token-to-ID order
  config.json             # hyperparameters, TensorFlow version, corpus hash
  metrics.json            # split statistics, validation loss/accuracy/perplexity
  history.json            # per-epoch metrics
  history.csv             # tabular training log
  training_history.png    # loss and accuracy curves
```

Perplexity is `exp(validation loss)` with the exponent capped at 80 for numerical safety. Lower loss alone does not establish useful writing, factual correctness, or transferable understanding.

## Project layout

```text
resumegpt/         # data preparation, model, sampling, and CLI
data/              # fictional sample corpus
notebooks/         # step-by-step walkthrough using the shared implementation
docs/              # measured example results and curve
tests/             # regression checks
.github/workflows/ # automated tests and train/reload/generate check
```

Run the checks locally:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The notebook is optional. Install `jupyterlab` separately to open `notebooks/ResumeGPT.ipynb`; use the same environment as the command-line project.

## Limitations and next experiments

The tokenizer is intentionally simple, generation has no end-of-sequence stopping rule, and outputs use space-separated tokens. Tiny corpora encourage memorization and repetition. There is no claim of improved language quality against the original notebook; the changes improve the training procedure and experiment tooling.

Useful next experiments are a bigram baseline, evaluation across independent documents, subword tokenization, and comparisons over several random seeds. Keep those experiments separate from claims supported by the included run.

## Credits

Based on Madhuranjan Kumar's [ResumeGPT](https://github.com/madhuranjank6/ResumeGPT) and the accompanying [TensorFlow resume-model article](https://medium.com/@madhuranjan763/building-a-personalized-llm-from-scratch-with-tensorflow-training-on-resume-data-257f4a067144). This repository adapts the supplied notebook and adds the implementation changes documented above. See [source and licensing notes](THIRD_PARTY_NOTICES.md). The repository's existing [MIT license](LICENSE) is retained for new contributions.
