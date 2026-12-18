# Compare OpenAI prompt confidence

Test whether a prompt edit reduced token confidence across matched OpenAI Chat Completions. Use for JSONL logprob comparisons, prompt regression gates or case-level drops without a second model call.

## Claude Code

~~~text
/plugin marketplace add Mattbusel/Every-Other-Token
/plugin install prompt-confidence@prompt-confidence-tools
~~~

## Codex

~~~sh
codex plugin marketplace add Mattbusel/Every-Other-Token
~~~

Open the plugin browser with /plugins, install **prompt-confidence** and start a new session.

## Local and CI usage

Use [the local guide](skills/prompt-confidence/SKILL.md) for inputs and result interpretation. The CLI runs on your own files. Install the [published executable](https://github.com/Mattbusel/Every-Other-Token/releases/tag/confidence-diff-v5.0.4) or build it from this repository. The Linux x64 release has SHA-256 digest

59e78d60ac85e0a8277bc3e4240d704cdf2a54aa85154bf085cba9eb2e7cf737

For GitHub Actions, copy the [manual workflow](skills/prompt-confidence/assets/check.yml) to .github/workflows/ and adjust its inputs. The action is pinned to the tested source revision and verifies the binary before running it. [View the integration tests](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/test-agent-plugin.yml).
