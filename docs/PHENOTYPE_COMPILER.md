# Phenotype Compiler v1

`persona/phenotype_compiler.py` turns trait genes into a compact,
deterministic phenotype prefix a model can consume, plus a policy
object downstream code enforces as numbers. It is stdlib-only; persona
stays dependency-free for this path. All examples here are synthetic.

Example output (synthetic genes):

```text
phenotype/v1|directness=90;warmth=80;caution=70;humour=30;formality=40|task:precision=100
```

Gene names stay readable and values are integer percents. The core
prefix (locked, identity and style genes) is byte-stable for the same
genome, so a local engine such as llmforge can reuse its prefix cache.
Volatile task genes render last, after the `|` separator, so a task
change does not invalidate the cached core. llmforge running locally
is the default path for this prefix; a cloud provider is used only
if the caller explicitly routes it there.

## Ceiling and shedding

The default ceiling is 96 tokens, configurable as a positive integer.
When a phenotype would exceed the ceiling, genes shed in a fixed
order — task genes before style genes — and every shed is recorded in
a visible shed log. Locked and identity genes are never shed; if the
unsheddable core alone exceeds the ceiling, compilation is refused
rather than silently truncated.

## Token counting

Pass a tokenizer callable (`tokenizer(text)` returning an int or a
sequence) for real token counts; the caller or llmforge supplies the
model's tokenizer. Without one, the compiler uses a calibrated
`ceil(0.55 * chars)` fallback. That fallback is an estimate, and it is
labelled as one in code (`tokens_are_estimate` /
`counts_are_estimates`). It overcounts the integer-percent format, so
it sheds early rather than overrunning the ceiling. Do not treat
fallback counts as real token counts.

## Allowlist and user data

The user-side trait allowlist is frozen and fail-closed: traits and
preferences only, numeric values in range. Facts, free text and
unknown keys are refused, not silently dropped. Private facts belong
in the memory store, never in the phenotype.

Trait values are visible to whatever model receives the prefix. If
the prefix is routed to a cloud model, those trait values go to that
provider. The compiled prefix, the genome hash and the shed log are
user data and should be handled that way: do not log them, publish
them, or include them in examples. Examples in this repo are
synthetic only.

## Privacy status

No privacy claim is made for this compiler or for persona. The
membership-inference gate for the optional LoRA adapter (AUC ≤ 0.55)
is not passed; the latest synthetic screening measured 0.908. The
compiler's structural tests use synthetic data only and say nothing
about trait adherence or response quality on a real model.

## Budget accountant

`BudgetAccountant` charges compiled phenotypes against a token budget
and refuses charges that would exceed it, without spending the budget
on a refused charge. It takes the same optional tokenizer callable;
without one, its counts are the labelled estimate described above.
