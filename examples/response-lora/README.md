# Single-turn response LoRA on ROCm

Run from this directory. Use a local Qwen3.5-0.8B model and UTF-8 JSONL with one user
and one assistant message per row, optionally preceded by a system message.
Both a messages array and separate system/user/assistant fields work.
Use only training rows. Reserve a separate set for quality evaluation.

Tested 2027-01-01 on Linux gfx1151, ROCm 7.2.4, PyTorch 2.10.0,
Transformers 5.12.0 and PEFT 0.22.0. Requires 16 GiB free by policy for this example.
The model must implement logits_to_keep and render the generation prompt as
an exact token prefix. Inputs over the limit fail before training.

```sh
python -B -m unittest
python response.py MODEL TRAIN.jsonl --benchmark 8 --control
python response.py MODEL TRAIN.jsonl --benchmark 8 --block 256
python response.py MODEL TRAIN.jsonl --train NEW_DIR --experimental-suffix --block 256
```

Benchmark warms both paths, alternates order and compares every trainable gradient
and the loss at initialization (rtol 1e-4, atol 1e-5). Inspect JSON lines and exit status.
Timing covers synchronized forward and backward only. Compare on your own data.
Block 256 passed eight paired examples here. Block 1 failed two. Keep full projection
(omit --experimental-suffix) if any check fails. The entire input remains visible
to attention. Only whole blocks before the first answer prediction skip the vocabulary head.

Training uses FP32 eager attention, batch one, one shuffled epoch, rank 16,
alpha 32, no dropout, AdamW at 2e-4 by default, gradient clipping at 1. It checks the
saved tensors and writes run.json on success. Use a fresh directory per run.
This experimental example does not resume training.
Compare against the base on unseen examples before deploying. It leaves the
existing QLoRA trainer and environment unchanged.

## Optional Unsloth comparison (2027-01-01)

Use separate processes. Importing Unsloth patches Transformers globally.
Use the same local multimodal Qwen3.5 snapshot, data, seed, PEFT configuration
and attention backend in both processes. For this architecture pass
--multimodal to both commands so LoRA skips model.visual. The input is text only.
This example uses the Transformers tokenizer for both paths and PEFT for LoRA.
It compares loaders, not every optimization in the Unsloth trainer.

```sh
export HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1 UNSLOTH_COMPILE_DISABLE=1
python response.py MODEL TRAIN.jsonl --multimodal --dev DEV.jsonl --train ref
python response.py MODEL TRAIN.jsonl --multimodal --dev DEV.jsonl --train fast --unsloth
python response.py MODEL TRAIN.jsonl --multimodal --dev DEV.jsonl --train candidate --unsloth --lr 2e-5 --require-improvement
```

Tested with Unsloth 2026.12.19, Zoo 2026.12.16 and TRL 1.20.0 in an
isolated environment on top of the ROCm stack above. No xformers or
bitsandbytes required for this FP32 test. Avoid changing the host Torch build.
Keep the same training rows for both runs. Check architecture, dtype, attention,
trainable count, initial_sha256 and encoded_rows_sha256 before comparing step_seconds
(includes the optimizer) and step_peak_bytes. Discard warmup and repeat
in reverse order. Development loss is total answer cross entropy divided by
the number of answer tokens. It is not classification accuracy. The optional
gate writes rejected.json and exits unsuccessfully before saving weights if
loss fails to decrease. Reserve an independent test set for final evaluation.

## Evaluate a specialist classifier

Use a local model directory containing config.json, pinned weights and a chat
template. Keep model files immutable. Train on one user/assistant pair per line
with an optional system turn. Choose hyperparameters on development data only.
Reserve a final JSONL file with unique id, user, label and optional system and
group fields. For example, a support task could use this held-out row:

```json
{"id":"ticket-17","user":"Where is my receipt?","label":"billing","group":"recent"}
```

For plain labels omit --prefix. When answers start with a fixed JSON field,
supply its exact prefix including whitespace. Example for a different task:

```sh
python evaluate.py candidate test.jsonl results.json --labels easy medium hard design unknown --prefix '{"class": "'
```

This loads the saved adapter with plain Transformers and PEFT in FP32 on one
GPU. It scores the next token with the adapter off and on. Each label must
append exactly one distinct token. Check this for every tokenizer. No free
generation, JSON validity or calibration is measured. Rows of the confusion
matrix are references, columns are predictions in --labels order. Macro F1
averages classes with support, including zero scores. Compare accuracy and
macro F1 with a majority classifier and a simple task baseline. Check groups
and rare classes before considering deployment. Retire a test split once used
to tune a model.

Keep provenance.json private. It fingerprints case-folded, trimmed user inputs
and config.json. Check duplicates before context enrichment too. Near duplicates,
related tasks and changed weights under the same config need separate checks.
For old runs without provenance.json only, --legacy-splits TRAIN DEV verifies
the ordered encoded examples against run.json and fingerprints the current
config. This cannot attest to the original config. Use a fresh output path.

## Frozen features for classification

For text-only causal models with a base_model returning last_hidden_state,
try a linear head before spending GPU time on more LoRA runs. This path
uses only the raw user string, including any context already appended.
Input JSONL has user and label strings. Alternatively set --field class to
read the class key in a JSON-encoded assistant string. Train and development
must cover the same labels. Use immutable local weights and tokenizer.

```sh
python head.py MODEL train.jsonl dev.jsonl run --field class
python predict_head.py run requests.jsonl predictions.jsonl
python -m unittest test_head
```

Mean pooling excludes right padding. The train split determines feature
normalization and class weights. Six full-batch AdamW trials share the same
in-memory features. Every five epochs the selection compares development
macro F1, correct count and then earlier epoch. The best head including
normalization goes to head.safetensors. Keep selection.json alongside it.
Keep provenance.json private. Prediction reads user strings and returns
zero-based row numbers and labels. It checks config and head hashes, not
model weights or tokenizer. Validate new model families for padding effects.
Use a separate untouched test set before release. Development selection alone
is insufficient. This head is separate from the generative LoRA adapter.

### Audit a classification run offline

Run `python audit.py evaluation.jsonl report.json` with the exact evaluation
file used by evaluate.py. This checks the data digest, prediction order and
metrics and shows how many examples the adapter gained or lost per group.
An unchanged score can conceal regressions. Use separate groups for synthetic
and real tasks. Do not select checkpoints on the final evaluation group.
This checks internal consistency only. Verify weight digests separately and
review the labels independently. Run `python -m unittest test_audit` for tests.
