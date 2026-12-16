# every-other-token: Watch a model doubt itself.

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

[![crates.io](https://img.shields.io/crates/v/every-other-token.svg?color=ff6a2b&labelColor=0c0d0b)](https://crates.io/crates/every-other-token) [![docs.rs](https://img.shields.io/docsrs/every-other-token?labelColor=0c0d0b)](https://docs.rs/every-other-token) [![CI](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/ci.yml/badge.svg)](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/ci.yml)

**A model never just answers. *It bets, one token at a time.*** Every answer a language model writes is a chain of bets. every-other-token streams the answer with the confidence of each token as it arrives, and can rewrite every other token mid-stream to show how much the next word depends on the last. OpenAI, Anthropic, Gemini, Ollama, or offline with no key.

| **1,165** | **4** | **351** | **33** |
|---|---|---|---|
| [tests in one binary](https://github.com/Mattbusel/Every-Other-Token) | [providers plus an offline mode with no API key](https://github.com/Mattbusel/Every-Other-Token) | [release downloads](https://github.com/Mattbusel/Every-Other-Token/releases) | [GitHub stars](https://github.com/Mattbusel/Every-Other-Token/stargazers) |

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