"""python -m resumegpt train|generate"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def train(args):
    import tensorflow as tf
    from .data import prepare
    from .model import build_model

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty. Choose a new --output to preserve the previous run.")
    text = Path(args.data).read_text(encoding="utf-8")
    tf.keras.utils.set_random_seed(args.seed)
    vocab, training, validation, stats = prepare(text, args.context, args.validation_fraction, args.vocab_size)
    model = build_model(len(vocab.tokens), context=args.context,
                        embedding_dim=args.embedding_dim, num_heads=args.heads,
                        ff_dim=args.ff_dim, blocks=args.blocks, dropout=args.dropout)
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    output.mkdir(parents=True, exist_ok=True)
    vocab.save(output / "vocabulary.json")
    config = {k: v for k, v in vars(args).items() if k != "handler"}
    config["data_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    config["tensorflow_version"] = tf.__version__
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model.summary()
    history = model.fit(*training, validation_data=validation, epochs=args.epochs,
                        batch_size=args.batch_size, verbose=2, callbacks=[
                            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                            tf.keras.callbacks.CSVLogger(str(output / "history.csv"))])
    model.save(output / "model.keras")
    evaluation = model.evaluate(*validation, verbose=0, return_dict=True)
    stats.update({"parameters": model.count_params(), "epochs_run": len(history.history["loss"]),
                  "validation_loss": evaluation["loss"],
                  "validation_accuracy": evaluation["accuracy"],
                  "validation_perplexity": math.exp(min(evaluation["loss"], 80))})
    (output / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (output / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, metric in zip(axes, ["loss", "accuracy"]):
        epochs = range(1, len(history.history[metric]) + 1)
        axis.plot(epochs, history.history[metric], label="Train")
        axis.plot(epochs, history.history["val_" + metric], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.title())
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "training_history.png", dpi=150)
    plt.close(fig)
    print(json.dumps(stats, indent=2))


def generate_text(args):
    import tensorflow as tf
    from . import model as registered_layers  # Register the positional layer before loading.
    from .data import Vocabulary
    from .sampling import generate
    run = Path(args.run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(run / "model.keras", compile=False)
    vocab = Vocabulary.load(run / "vocabulary.json")
    print(generate(model, vocab, args.prompt, config["context"], args.tokens,
                   args.temperature, args.top_k, args.repetition_penalty, args.seed))


def main():
    parser = argparse.ArgumentParser(description="Train a tiny causal Transformer on local resume text.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and save a new experiment")
    training.add_argument("--data", default="data/sample_resume.txt")
    training.add_argument("--output", default="artifacts/demo")
    for name, default in [("context", 64), ("vocab-size", 1200), ("embedding-dim", 96),
                          ("heads", 2), ("ff-dim", 384), ("blocks", 2),
                          ("epochs", 20), ("batch-size", 8), ("seed", 42)]:
        training.add_argument("--" + name, type=int, default=default)
    training.add_argument("--dropout", type=float, default=0.25)
    training.add_argument("--validation-fraction", type=float, default=0.2)
    training.set_defaults(handler=train)
    generation = commands.add_parser("generate", help="Continue a prompt using a saved experiment")
    generation.add_argument("--run", default="artifacts/demo")
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--tokens", type=int, default=50)
    generation.add_argument("--temperature", type=float, default=0.8)
    generation.add_argument("--top-k", type=int, default=20)
    generation.add_argument("--repetition-penalty", type=float, default=1.1)
    generation.add_argument("--seed", type=int, default=42)
    generation.set_defaults(handler=generate_text)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
