# Example run: fictional resume corpus

Measured on December 4, 2026 with Python 3.11, TensorFlow 2.19.0,
Keras 3.16.0, and a Windows CPU. This is a small educational experiment,
not a language-quality benchmark.

## Reproduce the configuration

```bash
python -m resumegpt train --epochs 8 --output artifacts/example
python -m resumegpt generate --run artifacts/example --prompt "My skills include" --tokens 30 --temperature 0.7 --top-k 10 --seed 42
```

All other settings use the defaults documented in the README. Exact numerical results
may vary with hardware and library versions. The run's [configuration](config.json)
includes the corpus SHA-256 hash and seed. [Raw metrics](metrics.json),
[history](history.json), and [samples](samples.json) are included for inspection.

## Measured results

| Measurement | Value |
| --- | --- |
| Corpus tokens | 543 |
| Train / validation tokens | 434 / 109 |
| Train / validation windows | 370 / 45 |
| Fitted vocabulary, including unknown | 218 |
| Model parameters | 265,754 |
| Epochs completed | 6 of 8; early stopping |
| Best epoch by validation loss | 3 |
| Restored validation loss | 5.7196 |
| Restored validation token accuracy | 19.20% |
| Restored validation perplexity | 304.80 |
| Validation tokens mapped to unknown | 35.78% |

![Training and validation loss and accuracy](training_history.png)

## Actual generated continuations

All examples use the saved, reloaded model, prompt `My skills include`, 30 appended
tokens, top-k 10, repetition penalty 1.1, and sampling seed 42.

Temperature **0.7**:

```text
My skills include a , and model . my projects from a useful . i worked with a fictional data . i build token from a short report , and . i worked
```

Temperature **1.0**:

```text
My skills include a fictional experiment . i prefer simple include a useful , readable data model the a collection . my simple notes . my education includes a simple , and wrote
```

Temperature **1.3**:

```text
My skills include and model language experiment . curves from a fictional data . my from model for a simple , probability , position to track prototype and a simple , and code
```

## Interpretation

Training loss drops while validation loss rises after the best epoch, showing overfitting
on this tiny corpus. Early stopping restores the best validation weights. The samples
remain repetitive and unreliable; this run does not support a claim of fluent writing.

The held-out tail contains many tokens absent from the training vocabulary. They are
mapped to the unknown token during scoring, which limits how much the perplexity says
about real writing quality. Overlapping validation windows also score some source tokens
multiple times. These scores are window-based diagnostics, not an independent test set
benchmark. The unknown token is excluded during generation, so samples and scoring have
different token constraints.

The experiment demonstrates training, model serialization, and autoregressive generation
with causal attention and disjoint corpus partitions. Assessment of generation quality
requires additional independent text, a baseline, and a broader tokenizer.
