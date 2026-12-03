# AI usage in Gaia

This file describes how AI tools are used in Gaia, so that testers, rating lists and
tournaments can label it accurately.

## Code

Gaia was born in 2003, long before AI coding tools. The current version, Gaia 4, is a
complete rewrite in Rust that has been developed with the help of Anthropic's Claude since
early 2026.

- Claude is used as a coding assistant: for debugging, generating tests and building
  various Python tools.
- Some SIMD code paths (ARM NEON, AVX2) were fully AI-generated.
- All design choices are made by the author, who writes the engine code with AI
  assistance, except for the SIMD paths.

## Neural network (NNUE)

Gaia's evaluation is an NNUE: a neural network trained on chess positions. It is machine
learning, unrelated to language models like Claude.

- Inference: Gaia's own code, written as described above. No code from other chess
  engines is used.
- Trainer: an in-house trainer written by the author, built on top of the Bullet library
  by Jamie Whiting (jw1912).
- Training data: positions from games played by Gaia, in self-play (generated with the
  engine's built-in datagen command) and in matches against other engines, then relabeled
  with the BT4 network from the Leela Chess Zero project. The games are Gaia's own; the
  evaluation targets come from BT4, which the Leela Chess Zero project releases publicly.

Questions or corrections: please open an issue.
