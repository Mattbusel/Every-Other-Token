# Every-Other-Token | OpenAI logprob regression tests for prompt changes

Compare token confidence across matched OpenAI Chat Completions in CI. Find prompt changes that lower confidence without calling a second model.

**Run `confidence-diff` without Rust** · [Linux x64](https://github.com/Mattbusel/Every-Other-Token/releases/download/confidence-diff-v5.0.4/confidence-diff-linux-x64) · [Windows x64, unsigned](https://github.com/Mattbusel/Every-Other-Token/releases/download/confidence-diff-v5.0.4/confidence-diff-windows-x64.exe) · [SHA-256](https://github.com/Mattbusel/Every-Other-Token/releases/download/confidence-diff-v5.0.4/SHA256SUMS)

[Claude Code and Codex plugin](plugins/prompt-confidence/) · [GitHub Actions workflow](#github-actions) · [Homebrew and Scoop](#prebuilt-cli)

**Try it locally** with stable Rust and Cargo from [the repository](https://github.com/Mattbusel/Every-Other-Token). Run these commands from the repository root.

```sh
cargo run --example confidence_diff -- examples/reference.jsonl examples/changed.jsonl 0.10
```

**Sample result** — The invoice example drops from 0.9512 to 0.4966. The command deliberately exits 1. Pass reference.jsonl twice for a green run.

Add a unique case string to each response in two JSONL files. Capture choices[0].logprobs.content with the same model and tokenizer. The threshold is an absolute drop in geometric mean token probability. Missing cases or scores fail. Pair this signal with correctness tests because confident answers can be wrong.

**Already using Promptfoo?** [Compare two saved evaluations](examples/promptfoo/README.md) without another API call. Both sample invoices return the right currency and pass the perplexity limit. The paired check still catches the Boston result falling from 0.9512 to 0.4966.

[Request a prompt regression pilot](mailto:mattbusel@gmail.com?subject=Every%20Other%20Token%20regression%20pilot)

## GitHub Actions

Capture Chat Completions with `logprobs: true` and add a unique `case` string to each JSONL row. Use the same tokenizer. The example intentionally fails. Compare the reference file to itself for a passing run. This measures confidence, so keep correctness assertions alongside it.

Save [the workflow](https://github.com/Mattbusel/Every-Other-Token/blob/main/examples/confidence-diff.yml) as `.github/workflows/confidence-diff.yml` on your default branch. Select **Actions → OpenAI Logprob Regression Check → Run workflow**. The checkout loads this project’s fixtures. Remove the `repository` and `ref` lines and set both paths to use files from your own checkout. The action verifies the Linux x64 executable against a pinned SHA-256 before running it. The JSONL report includes case IDs. Remove the upload step for sensitive reports. You can read the file in the same job with `${{ steps.check.outputs.report }}`.

```yaml
name: OpenAI Logprob Regression Check
on: [workflow_dispatch]
permissions:
  contents: read
jobs:
  confidence-diff:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803
        with:
          persist-credentials: false
          repository: Mattbusel/Every-Other-Token
          ref: f210a142883cc97266bd1e97ef6e741239b6aaec
      - uses: Mattbusel/Every-Other-Token@f210a142883cc97266bd1e97ef6e741239b6aaec
        id: check
        with:
          baseline: 'examples/reference.jsonl'
          candidate: 'examples/changed.jsonl'
          max_drop: '0.10'
      - name: Save JSONL
        if: always() && steps.check.outputs.report != ''
        uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02
        with:
          name: confidence-diff
          path: ${{ steps.check.outputs.report }}
          retention-days: 3
```

## Prebuilt CLI

Compare matching cases from two JSONL captures. Add a unique case field to each response. A drop in geometric mean token probability above your threshold fails the check. Run correctness tests alongside this signal.

Linux x86-64 with Homebrew and glibc 2.35 or later

```sh
brew install mattbusel/tap/confidence-diff
confidence-diff reference.jsonl changed.jsonl 0.10
```

Windows x64 with Scoop

```powershell
scoop bucket add mattbusel https://github.com/Mattbusel/scoop-bucket
scoop install mattbusel/confidence-diff
```

Replace the file names with your saved responses. For a direct download, verify [the checksum](https://github.com/Mattbusel/Every-Other-Token/releases/download/confidence-diff-v5.0.4/SHA256SUMS) before running the binary. On Linux, run `chmod +x confidence-diff-linux-x64` and use `./confidence-diff-linux-x64` in place of `confidence-diff`.

[Request help calibrating a regression threshold](mailto:mattbusel@gmail.com?subject=Prompt%20regression%20integration)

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