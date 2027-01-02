# Frozen encoders for private query routing

This standalone experiment compares heads on fixed features, then checks whether
a student head benefits from teacher probabilities. It leaves all language model
weights untouched. The output is a diagnostic report, not a deployable model.

Prepare two UTF-8 JSONL files with one object per line, for example
`{"text":"Find the invoice parser in src/billing","label":"lookup"}`.
Any repository evidence belongs in text and must be available at prediction time.
Keep related tasks together when splitting. Hold back an independent test set.
Use at least two classes and four training examples per class. Both files need
all classes. Exact duplicates after whitespace normalization are rejected.
Cross-validation stratifies by label, so near duplicates across folds can still
inflate results. Use the same ordered inputs for all encoders.

Run from this directory. Use Python with NumPy, PyTorch and Transformers with
native GTE, Qwen3 and Qwen3.5 support for extraction. CPU comparisons require
NumPy, SciPy and scikit-learn supporting LogisticRegression(alpha=...). Local
model directories should contain verified weights and tokenizers. No remote
model code is required. Set revision to the actual commit or weight digest.
The revision is recorded as provided. Store all outputs outside the repository.
Embeddings, reports, labels and hashes may reveal private information.

~~~sh
python router.py train.jsonl dev.jsonl /private/q.npz extract /models/qwen3-embedding --revision "$Q_REV"
python router.py train.jsonl dev.jsonl /private/g.npz extract /models/gte --revision "$G_REV"
python router.py train.jsonl dev.jsonl /private/s.npz extract /models/qwen35 --revision "$S_REV"
python router.py train.jsonl dev.jsonl /private/q.json compare /private/q.npz
python transfer.py train.jsonl dev.jsonl /private/results.json /private/s.npz /private/q.npz /private/g.npz
python -m unittest test_router test_transfer
~~~

Extraction defaults to FP32 on ROCm via the cuda device interface. Pass
`--device cpu` for CPU. Inputs exceeding 1024 tokens fail instead of being
truncated. The comparison uses raw text without a chat template or retrieval
instruction. Pooling uses the final non-padding token for Qwen3-Embedding,
the first token for multilingual GTE, and the masked mean from the Qwen3.5
text backbone. Ignore an extra classifier head only when loading the GTE base
encoder from a checkpoint that also contains a token classifier.

The compare command selects a linear or 64-unit MLP head by four-fold training
macro-F1 with inverse square-root class weighting. Nonconverged candidates
are excluded. A failed final fit stops the run. Report rows are true classes
in the listed order and columns are predictions. The input digest binds the
cache to ordered texts. The report additionally hashes the full input rows.

Transfer compares character and word TF-IDF, concatenated teacher embeddings,
their combination, and direct versus distilled student heads. The hybrid teacher
produces out-of-fold probabilities on training rows only. Each fold fits its
own vocabulary. Targets mix 75% of the original one-hot label with 25% of the
teacher distribution. Only the student embedding is required for student scoring.
These are exploratory dev results. Check rare-class recall and compare against a
simple rule or lexical model before considering deployment. Review uncertain
labels independently. No QLoRA compatibility or accuracy claim is implied.

For a paired comparison, supply a reference cache on the same ordered inputs.

~~~sh
python router.py train.jsonl dev.jsonl /private/pair.json compare /private/s.npz --baseline /private/q.npz
~~~

Each encoder selects its own head on the same training folds. The report counts
dev rows that both classifiers got right, only the candidate got right (gained),
only the baseline got right (lost), or both missed. Counts are grouped by true
class and summed overall. Two wrong answers can differ. The report omits
individual predictions. Small gains on a reused dev split need independent
confirmation.
