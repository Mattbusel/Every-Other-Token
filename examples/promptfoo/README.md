# Compare token confidence across Promptfoo evaluations

Both invoice prompts return the right currencies. Both pass an absolute perplexity limit of 3. The candidate assigns roughly half as much probability to the correct Boston answer. The paired check flags Boston and leaves Tokyo alone.

| Case | Answer | Baseline probability | Candidate probability | Maximum drop 0.10 |
| --- | --- | ---: | ---: | --- |
| invoice-us | USD | 0.9512 | 0.4966 | Fail |
| invoice-jp | JPY | 0.9512 | 0.9512 | Pass |

These are deterministic fixture scores. Use exact-match or other task-specific assertions as your measure of correctness. Token confidence can drop when a valid answer is reworded.

## Run without a provider account

Run the [workflow](https://github.com/Mattbusel/Every-Other-Token/actions/workflows/promptfoo.yml) on a fork, or use Bash from this directory with Node 24, Promptfoo and the [confidence-diff CLI](https://github.com/Mattbusel/Every-Other-Token#prebuilt-cli) installed.

```bash
for revision in baseline candidate; do
  INVOICE_REVISION="$revision" promptfoo eval -c promptfooconfig.yaml --no-cache -o "$revision.json"
  node export.mjs "$revision.json" > "$revision.jsonl"
done
confidence-diff baseline.jsonl candidate.jsonl 0.10
```

The example intentionally exits 1. Compare the baseline to itself for a passing check. The workflow verifies that only the US row regresses.

## Use your own saved results

Use one provider, one prompt and a unique string `vars.case` per row in each run. Keep the same model and tokenizer. Preserve the full JSON export with token scores. The converter reads `response.logProbs` or raw OpenAI Chat Completions `logprobs.content`. It rejects missing scores, duplicate IDs and provider errors. If your provider supports it, enable logprobs or include Promptfoo's perplexity assertion.

Run `node export.mjs old.json > old.jsonl` and repeat for the candidate, then pass the files to the [GitHub Action](https://github.com/marketplace/actions/openai-logprob-regression-check). The converter keeps only case IDs and numeric log probabilities. Keep the original exports private and avoid identifying information in IDs.

[Request an evaluation pilot](mailto:mattbusel@gmail.com?subject=Promptfoo%20confidence%20pilot)
