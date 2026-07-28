# Judge-model validation (Cohen's kappa)

## Why this exists

`LLMEvaluator` (`llmops_common/eval/evaluator.py`) asks a local Ollama model
to score another model's output on faithfulness and relevance, as a
continuous `[0, 1]` value. Until now, nothing checked whether this judge's
scores actually agree with a human's judgment — the judge was trusted by
construction, not validated.

Cohen's kappa (κ) is the standard statistic for this: chance-corrected
agreement between two raters (here, the judge model and a human) on the
same items. It answers "does this judge's scoring track real quality, or is
it closer to noise?" — a prerequisite for treating its output as evidence
of anything, in a thesis or otherwise.

## What κ does and doesn't license claiming

κ is a statement about **agreement**, not about which rater is "right." A
high κ means the judge's binned scores track a human's judgment closely
enough to trust *relative* comparisons (model A's judge score being higher
than model B's judge score means something). It does **not** mean the
judge's raw `[0, 1]` score is a valid *absolute* measurement of quality —
only that a threshold-based reading of it correlates with human agreement.

Standard interpretation (Landis & Koch, 1977), applied by
`llmops_common.eval.validate_judge.interpret_kappa()`:

| κ range | Interpretation |
|---|---|
| < 0 | no agreement |
| 0.00 – 0.20 | slight agreement |
| 0.20 – 0.40 | fair agreement |
| 0.40 – 0.60 | moderate agreement |
| 0.60 – 0.80 | substantial agreement |
| 0.80 – 1.00 | almost perfect agreement |

As a rule of thumb: κ ≥ 0.60 is the threshold most methodology writeups use
before treating an automated judge as license for *relative* claims (e.g.
"the fine-tuned model's faithfulness improved"). Below that, judge scores
should be reported as a weak signal alongside other evidence, not cited on
their own.

## Workflow

The full workflow lives in `llmops_common.eval.validate_judge` (the kappa
math) and `scripts/validate_judge_labeling.py` (a CLI wrapper around it —
no new UI needed).

1. **Collect real judge-scored outputs.** Run a real batch against a lab
   that uses `LLMEvaluator` (e.g. `rag-benchmark-lab`) and export the
   outputs to JSON — a list of objects shaped like:
   ```json
   {
     "query": "...",
     "context": "...",
     "actual": "...",
     "judge_faithfulness": 0.9,
     "judge_relevance": 0.8
   }
   ```

2. **Sample 50-100 of them for labeling:**
   ```bash
   python scripts/validate_judge_labeling.py sample \
       --input judge_outputs.json --output labeling.csv --n 50
   ```
   This writes `labeling.csv` with the judge's scores plus two blank
   columns, `human_faithfulness` and `human_relevance`.

3. **Label by hand.** Open `labeling.csv` and fill in `human_faithfulness`/
   `human_relevance` for each row with your own judgment, using the same
   scale the judge is binned to (0/1 by default — see step 4).
   Partially-labeled files are fine; only rows with a filled-in value for a
   given dimension count toward that dimension's κ.

4. **Compute the report:**
   ```bash
   python scripts/validate_judge_labeling.py report --input labeling.csv
   ```
   This bins each continuous judge score against `--thresholds` (default
   `0.5`, i.e. binary) and prints κ + its interpretation + `n` for both
   faithfulness and relevance.

## Result

**Not yet run against real data.** This issue shipped the validation
tooling (κ computation + the sample/label/report workflow above); the
actual labeling requires a real Ollama-backed batch run and genuine human
judgment on the sampled outputs, neither of which can be produced
synthetically without defeating the point of the check. Once a real
labeled sample exists, replace this section with the actual κ values, `n`,
and the resulting methodological statement (e.g. "κ=0.7 → valid for
relative comparison, not as an absolute score").
