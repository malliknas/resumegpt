# Source and adaptation notes

This project uses the user-supplied `ResumeGPT-main.zip` as its implementation starting point.
Its `resumeGpt.ipynb` comes from Madhuranjan Kumar's
[ResumeGPT repository](https://github.com/madhuranjank6/ResumeGPT), accompanying
[Building a Personalized LLM from Scratch with TensorFlow: Training on Resume Data](https://medium.com/@madhuranjan763/building-a-personalized-llm-from-scratch-with-tensorflow-training-on-resume-data-257f4a067144).

The sinusoidal positional encoding and the embedding / attention / feed-forward / next-token
training structure in `resumegpt/model.py` were adapted from that notebook.
This adaptation adds causal masking, per-head key dimensions, a variable-length input,
registered Keras serialization, disjoint corpus partitions, JSON vocabulary storage,
experiment metadata, controlled sampling, and regression tests. The original notebook's
resume, tokenizer, rendered outputs, and training image are not republished.

No license file was present in the supplied ZIP. The repository's existing MIT license
is retained for the new contributions; it does not grant additional rights to upstream
material. Upstream authorship remains with its original author. Consult the upstream
project for permission and terms governing its material.
