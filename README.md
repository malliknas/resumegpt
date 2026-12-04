# ResumeGPT

## Abstract

ResumeGPT is a word-level, decoder-only Transformer implemented in TensorFlow for next-token prediction on resume text. The model is trained from randomly initialized weights using a local text corpus. The project examines data preparation, causal self-attention, model training, and autoregressive text generation under limited-data conditions.

## Objective

The objective is to study how a small Transformer learns patterns in resume text and how sampling parameters affect generated continuations. Training loss, held-out loss, token accuracy, and perplexity are recorded. Generated samples are examined for coherence and repetition.

## Dataset

The included corpus, `data/sample_resume.txt`, contains a fictional resume. It produces 543 tokens under the implemented tokenizer. The first 80% of tokens form the training partition, and the remaining 20% form the validation partition. The vocabulary is fitted only on the training partition. Unseen tokens are mapped to `<unk>`.

Additional resume text can be supplied as a UTF-8 `.txt` file. Each partition must contain more tokens than the selected context length. Local resume files can be stored in `data/private/`, which is excluded from Git tracking. Model artifacts can retain information from the training corpus.

## Methodology

Text is lowercased and tokenized into words and punctuation. Training examples are fixed-length windows with targets shifted forward by one token. For example:

```text
Input:  my skills include python
Target: skills include python and
```

The corpus is split before window construction so that training and validation windows do not share source positions. Windows overlap within each partition. Repeated phrases may still occur in both partitions.

The model consists of token embeddings, sinusoidal positional encodings, causal self-attention, and feed-forward layers. Residual connections, layer normalization, and dropout are applied within the network. A linear vocabulary projection produces next-token logits. The training objective is sparse categorical cross-entropy.

```mermaid
flowchart TD
    A[UTF-8 text] --> B[Tokenization and corpus split]
    B --> C[Training vocabulary and separate windows]
    C --> D[Token embeddings and positional encodings]
    D --> E[Causal Transformer blocks]
    E --> F[Next-token logits and cross-entropy]
    F --> G[Training and validation]
    G --> H[Saved model and vocabulary]
    H --> I[Autoregressive generation]
```

During generation, the model receives the most recent context tokens and predicts a distribution over the vocabulary. A token is sampled and appended to the sequence. This process continues for the requested number of tokens. The unknown token is excluded from sampling.

### Step-by-step procedure

The following diagram describes the training and generation procedures in simple terms. The words shown are an illustration of a training example, not a claim about the generated output.

```mermaid
flowchart TD
    subgraph TRAIN[Training]
        A["1. Read the resume text<br/>Split it into words and punctuation"]
        B["2. Separate the data<br/>First 80% for training; final 20% for validation"]
        C["3. Assign a number to each training token<br/>Use this vocabulary to encode both partitions"]
        D["4. Predict the next token from earlier tokens<br/>Example: my skills include → python<br/>Compare with the actual next token and adjust the weights"]
        E["5. Repeat over training windows and epochs<br/>Check validation loss after each epoch<br/>Stop if it no longer improves for the specified patience"]
        F["6. Restore the weights with the lowest validation loss<br/>Save the model, vocabulary, and experiment records"]
        A --> B --> C --> D --> E --> F
    end
    subgraph GENERATE[Text generation]
        G["7. Enter a prompt<br/>Example: my skills include"]
        H["8. Estimate scores for possible next tokens<br/>Select one using the sampling settings"]
        I["9. Append the selected token to the text<br/>Use the most recent context to predict again"]
        J["10. Return the text<br/>Stop after the requested number of new tokens"]
        G --> H --> I
        I -->|More tokens needed| H
        I -->|Requested count reached| J
    end
    F --> G
```

During training, predictions are made at every position in each window, using only the preceding tokens and the token at that position. The targets are the following tokens. Validation text is used to evaluate the model and select weights; it is not used to update the weights. During generation, the model uses its own selected tokens as input for subsequent predictions, so errors can accumulate.

## Model configuration

| Parameter | Default |
| --- | --- |
| Context length | 64 tokens |
| Maximum vocabulary size | 1,200, including `<unk>` |
| Embedding dimension | 96 |
| Attention heads | 2 |
| Transformer blocks | 2 |
| Feed-forward dimension | 384 |
| Dropout | 0.25 |
| Batch size | 8 |
| Maximum epochs | 20 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Early stopping | Validation loss, patience 3 |
| Random seed | 42 |

Each attention head uses `embedding_dim / heads` dimensions. The output dimension equals the fitted vocabulary size. Early stopping restores the weights from the epoch with the lowest validation loss.

## Installation

Use Python 3.11. Create a local checkout and Python environment:

```bash
git clone https://github.com/malliknas/resumegpt.git
cd resumegpt
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Training and generation

Train on the included corpus:

```bash
python -m resumegpt train --data data/sample_resume.txt --output artifacts/demo
```

Generate a continuation from the saved model:

```bash
python -m resumegpt generate --run artifacts/demo --prompt "My skills include" --tokens 40
```

To supply a separate corpus:

```bash
python -m resumegpt train --data data/private/resume.txt --output artifacts/personal --epochs 20
```

Use a separate output directory for each experiment. Training refuses to overwrite a nonempty output directory. Prompts must contain at least one token from the fitted vocabulary.

### Sampling parameters

```bash
python -m resumegpt generate --run artifacts/demo --prompt "My projects include" --temperature 0.7 --top-k 10 --repetition-penalty 1.2 --seed 42
```

| Parameter | Description |
| --- | --- |
| `--temperature` | A positive value controlling the sharpness of the sampling distribution. |
| `--top-k` | Number of highest-scoring eligible tokens retained for sampling; `0` disables filtering. |
| `--repetition-penalty` | A value of at least 1 applied to tokens occurring in the preceding 20 positions. |
| `--seed` | Random seed for sampling. |
| `--tokens` | Number of tokens to append. |

All command-line parameters are listed by `python -m resumegpt train --help` and `python -m resumegpt generate --help`.

## Results

The recorded experiment used the included fictional corpus and the default configuration with a maximum of eight epochs. Early stopping ended training after six epochs and restored the weights from epoch three.

| Measurement | Observed value |
| --- | --- |
| Training / validation tokens | 434 / 109 |
| Training / validation windows | 370 / 45 |
| Fitted vocabulary size | 218 |
| Model parameters | 265,754 |
| Restored validation loss | 5.5949 |
| Restored validation token accuracy | 15.76% |
| Restored validation perplexity | 269.05 |
| Validation tokens mapped to `<unk>` | 35.78% |

![Training and validation loss and token accuracy](docs/training_history.png)

Training loss decreased while validation loss increased after epoch three, indicating overfitting. Generated continuations contained repetition and grammatical errors. The full configuration, recorded samples, and interpretation are provided in the [experiment report](docs/example-run.md).

Perplexity is computed as `exp(validation loss)`, with the exponent capped at 80 for numerical safety. Scores are computed over overlapping validation windows, and some source tokens are therefore scored more than once. The proportion of unknown tokens also limits interpretation of these metrics.

## Saved artifacts

Each training run produces:

```text
artifacts/demo/
  model.keras
  vocabulary.json
  config.json
  metrics.json
  history.json
  history.csv
  training_history.png
```

These files store the model, vocabulary, hyperparameters, corpus hash, software metadata, evaluation metrics, and training history. Numerical results can differ across hardware and dependency environments despite using the same random seed.

Training records SHA-256 hashes for the model and vocabulary in `config.json`. Loading checks these hashes when present and verifies the vocabulary size and context length against the model. All files from an experiment should be kept together.

## Validation

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover causal attention, model serialization, corpus partitioning, vocabulary storage, artifact consistency, numerical stability during sampling, prompt validation, and generation context limits. GitHub Actions also performs a one-epoch training run followed by loading and generation.

The notebook at `notebooks/ResumeGPT.ipynb` presents data preparation, training, and generation sequentially. Install `jupyterlab` separately to execute it in the same Python environment.

## Limitations

- A single resume provides insufficient data for general language modeling.
- The word-level tokenizer has limited coverage of unseen terms.
- A held-out segment of one document does not provide an independent measure of generalization across documents.
- The model can memorize phrases and generate unsupported statements.
- Generation uses a fixed token count without an end-of-sequence stopping rule.
- Lower validation loss does not establish factual correctness or useful writing quality.

Further work includes comparison with a statistical baseline, evaluation on independent documents, subword tokenization, and repeated experiments with different random seeds.

## Project layout

```text
resumegpt/          # model, data preparation, sampling, and command-line interface
data/               # fictional sample corpus
notebooks/          # training and evaluation notebook
docs/               # experiment records and training curves
tests/              # automated tests
.github/workflows/  # continuous integration
```

## Licensing

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
