# Every-Other-Token | OpenAI logprob regression tests for prompt changes

Compare token confidence across matched OpenAI Chat Completions in CI. Find prompt changes that lower confidence without calling a second model.

**Try it locally** with stable Rust and Cargo from [the repository](https://github.com/Mattbusel/Every-Other-Token). Run these commands from the repository root.

```sh
cargo run --example confidence_diff -- examples/reference.jsonl examples/changed.jsonl 0.10
```

**Sample result** — The invoice example drops from 0.9512 to 0.4966. The command deliberately exits 1. Pass reference.jsonl twice for a green run.

Add a unique case string to each response in two JSONL files. Capture choices[0].logprobs.content with the same model and tokenizer. The threshold is an absolute drop in geometric mean token probability. Missing cases or scores fail. Pair this signal with correctness tests because confident answers can be wrong.

Braintrust and Promptfoo support broad evaluation suites. Add this local check when you already have logprobs and need to inspect a change without another inference call.

[Request a prompt regression pilot](mailto:mattbusel@gmail.com?subject=Every%20Other%20Token%20regression%20pilot)

## Library and installation

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

[![crates.io](https://img.shields.io/crates/v/every-other-token.svg?color=ff6a2b&labelColor=0c0d0b)](https://crates.io/crates/every-other-token) [![docs.rs](https://img.shields.io/docsrs/every-other-token?labelColor=0c0d0b)](https://docs.rs/every-other-token) [![CI](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/ci.yml/badge.svg)](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/ci.yml)

**A model never just answers. *It bets, one token at a time.*** Every answer a language model writes is a chain of bets. every-other-token streams the answer with the confidence of each token as it arrives, and can rewrite every other token mid-stream to show how much the next word depends on the last. OpenAI, Anthropic, Gemini, Ollama, or offline with no key.


```sh
cargo install --locked every-other-token
```

[Try it in the browser](https://every-other-token.vercel.app/play/) · [Windows .exe](https://gitlab.com/mattbusel/Every-Other-Token/-/releases/permalink/latest/downloads/every-other-token-windows-x86_64.exe)

**Already done.**

- **Confidence on every token, as it streams.** The model's own probabilities, rendered while it writes.
- **It rewrites every other token mid-answer.** Perturb the stream and watch how the model recovers, or doesn't.
- **Four providers, one binary.** OpenAI, Anthropic, Gemini and Ollama, plus a mock mode that runs anywhere with no key.
- **1,165 tests.** A research toy built like production software, with a Python package, a WebSocket API and a research schema.

**Where this goes.**

- **Confidence as a UI primitive.** Built so uncertainty is something users see, not something engineers log.
- **Interpretability for everyone.** Where this goes: probing how models think without a research lab.

Project site: https://mattbusel.github.io/Every-Other-Token/

## Install

```sh
cargo install --locked every-other-token
```

## Use

```console
$ every-other-token "Why is the sky blue?" --provider mock
The kciuq brown xof jumps revo the yzal dog. This si a kcom response rof prompt: Why si the yks blue?
24 tokens streamed, 12 transformed
```

[Try it in the browser](https://every-other-token.vercel.app/play/) · [Windows .exe](https://gitlab.com/mattbusel/Every-Other-Token/-/releases/permalink/latest/downloads/every-other-token-windows-x86_64.exe) · [crates.io](https://crates.io/crates/every-other-token) · [docs.rs](https://docs.rs/every-other-token)

More: [docs/DETAILS.md](docs/DETAILS.md)

License: MIT