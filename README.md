# Alif / MSSE — Data Pipelines

Data pipelines by **Abdul Mateen** (MK Enterprise AI) for **Urdu, Arabic, English, Code, Math, Reasoning and Cybersecurity** text. They stream public datasets, clean and deduplicate them, and write resumable, checksummed shards for LLM pretraining.

**Hugging Face:** [Datasets](#datasets) · [Models](#models) · [Tokenizer](https://huggingface.co/Mateenkhan1122/alif-tokenizer)

## Contents

- [Datasets](#datasets) and [Models](#models)
- [Source datasets and targets](#source-datasets-and-targets)
- [How the pipeline works](#how-the-pipeline-works)
- [Cleaning](#cleaning) and [Deduplication](#deduplication)
- [Shards, checkpoints and resume](#shards-checkpoints-and-resume)
- [Setup](#setup-google-colab), [Limitations](#known-limitations), [Licenses](#licenses)

## Datasets

Published as JSONL. Sizes are Hugging Face storage as of 28 December 2026.

| Category | Dataset | Size |
|---|---|---|
| Urdu | [alif-urdu-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-urdu-jsonl) | 3.97 GB |
| Arabic | [alif-arabic-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-arabic-jsonl) | 9.39 GB |
| English | [alif-english-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-english-jsonl) | 2.34 GB |
| Math | [alif-math-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-math-jsonl) | 2.18 GB |
| Code | [alif-code-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-code-jsonl) | 2.01 GB |
| Reasoning | [alif-reasoning-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-reasoning-jsonl) | 1.2 GB |
| Cybersecurity | [alif-cyber-jsonl](https://huggingface.co/datasets/Mateenkhan1122/alif-cyber-jsonl) | 401 MB |

```python
from datasets import load_dataset

ds = load_dataset("Mateenkhan1122/alif-urdu-jsonl", split="train", streaming=True)
print(next(iter(ds)))
```

The notebooks here write `.bin.gz` shards. The JSONL export step for the published datasets is not part of these notebooks; `scripts/read_shard.py --jsonl` converts a single shard.

## Models

23 sparse Mixture-of-Experts base models (MSSE family), each trained for one category: 98,550,272 parameters, 12 layers, hidden size 512, 48,000-token vocabulary, trained on sequences of 2048 tokens. They have no instruction tuning or safety alignment. See each model card for usage (the models use a custom `ALIF` class).

| Category | Models | Training tokens each (target) |
|---|---|---|
| Urdu | [01](https://huggingface.co/Mateenkhan1122/alif-urdu-01-100m) · [02](https://huggingface.co/Mateenkhan1122/alif-urdu-02-100m) · [03](https://huggingface.co/Mateenkhan1122/alif-urdu-03-100m) · [04](https://huggingface.co/Mateenkhan1122/alif-urdu-04-100m) · [05](https://huggingface.co/Mateenkhan1122/alif-urdu-05-100m) · [06](https://huggingface.co/Mateenkhan1122/alif-urdu-06-100m) · [07](https://huggingface.co/Mateenkhan1122/alif-urdu-07-100m) · [08](https://huggingface.co/Mateenkhan1122/alif-urdu-08-100m) | 625M |
| Arabic | [01](https://huggingface.co/Mateenkhan1122/alif-arabic-01-100m) · [02](https://huggingface.co/Mateenkhan1122/alif-arabic-02-100m) · [03](https://huggingface.co/Mateenkhan1122/alif-arabic-03-100m) · [04](https://huggingface.co/Mateenkhan1122/alif-arabic-04-100m) · [05](https://huggingface.co/Mateenkhan1122/alif-arabic-05-100m) · [06](https://huggingface.co/Mateenkhan1122/alif-arabic-06-100m) · [07](https://huggingface.co/Mateenkhan1122/alif-arabic-07-100m) · [08](https://huggingface.co/Mateenkhan1122/alif-arabic-08-100m) | 625M |
| English | [01](https://huggingface.co/Mateenkhan1122/alif-english-01-100m) | 500M |
| Code | [01](https://huggingface.co/Mateenkhan1122/alif-code-01-100m) · [02](https://huggingface.co/Mateenkhan1122/alif-code-02-100m) | 500M |
| Math | [01](https://huggingface.co/Mateenkhan1122/alif-math-01-100m) · [02](https://huggingface.co/Mateenkhan1122/alif-math-02-100m) | 500M |
| Reasoning | [01](https://huggingface.co/Mateenkhan1122/alif-reasoning-01-100m) | 500M |
| Cybersecurity | [01](https://huggingface.co/Mateenkhan1122/alif-cyber-01-100m) | 100M |

All use [alif-tokenizer](https://huggingface.co/Mateenkhan1122/alif-tokenizer). The model and tokenizer repositories are released under CC BY 4.0.

## How the pipeline works

```mermaid
flowchart LR
  A[Stream rows] --> B[Extract text] --> C[Clean] --> D[PII and secrets] --> E[Dedup] --> F[Count tokens] --> G[1M-token shard] --> H[Drive] --> I[Manifest commit]
```

1. **Stream.** Sources are read with `datasets` in streaming mode, so nothing is downloaded in full. At most 3 streams are open at once, rotating every 4 commits.
2. **Extract.** Each row gives at most one document. Q&A rows become labelled blocks, chat rows become `User:` / `Assistant:` turns, and multiple-choice rows become question, choices and answer. Unlabelled questions are skipped.
3. **Clean** in parallel worker processes (details below).
4. **Deduplicate** (details below).
5. **Count tokens.** Documents under 16 tokens (10 for Reasoning) or over 200,000 are rejected.
6. **Route.** Each kept document goes to the BPE set until that is full, then to the main set, so a document is never written to both.

Every rejection is counted by source and reason in `manifest.json` (for example `s3_not_urdu`, `s4_dup_lines`, `s7_near_dup`).

## Cleaning

| Stage | What it does |
|---|---|
| 1. Decode and normalize | Repairs mojibake (`ftfy`), applies NFKC for Urdu, Arabic, English and cyber web text (NFC elsewhere, to protect math and code symbols), removes control and invisible characters, tidies whitespace, rejects bad encoding |
| 2. HTML and boilerplate (web text) | Extracts the main text (`trafilatura`, BeautifulSoup), removes tags and entities, drops short menu, cookie and footer lines in English, Urdu and Arabic |
| 3. Language and script (not code) | Urdu/Arabic need at least 85% Arabic-script letters plus language-specific letter checks; English needs at least 90% Latin; `lingua` confirms where available. Math, reasoning and cyber Q&A need at least 50% Latin |
| 4. Quality (not code) | For Urdu/Arabic: removes tatweel, unifies letter variants and digits, strips harakat (standard version). Filters on length, word length, symbols, digits, URLs, spam, repeated lines, paragraphs and n-grams |
| 4. Quality (code) | 60 to 600,000 characters; rejects very long lines, auto-generated files, base64/hex blobs, mostly non-ASCII or highly repetitive files |
| 5. PII | Replaces emails and Pakistani CNIC numbers with tags everywhere. Urdu, Arabic, English and cyber text also get phone, card, IBAN and public IP redaction. Documents full of contact details are dropped |
| 6. Secrets | Drops documents containing API keys, tokens or private keys |

Web text (Urdu, Arabic, English, cyber web) has stricter limits than curated text: for example at least 300 characters and 50 words, against 60 characters and 10 words.

Automated filtering is not perfect. Review data before relying on it.

## Deduplication

Deduplication runs on the **cleaned** text, in two layers.

**1. Exact duplicates.** The text is lowercased and whitespace is collapsed, then hashed (64-bit BLAKE2b). A hash seen before means the document is rejected (`s7_exact_dup`).

**2. Near duplicates (MinHash + LSH).** This catches copies with small edits.

- The text is split into overlapping word groups: 5 words (3 for documents under 100 words). Only the first 20,000 words are used.
- 96 MinHash values summarize those groups as a fingerprint.
- The fingerprint is cut into 12 bands of 8 values. If **any one band** matches an earlier document, the new one is rejected (`s7_near_dup`).
- Documents under 30 words get the exact check only.

The method is probabilistic. Approximate chance of catching a pair, by how similar their word groups are (Jaccard similarity):

| Similarity | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|
| Chance of being caught | about 5% | about 18% | about 51% | about 89% | almost 100% |

**Scope**

| Compared against | Deduplicated? |
|---|---|
| Earlier documents from any source in the same pipeline run | Yes |
| Main set vs BPE set of that run | Yes |
| Earlier sessions of the same run (after a restart) | Yes, the index is rebuilt from Drive |
| Worker A vs worker B | **No** (they read different rows, but the same text can sit in two rows) |
| Different pipelines, or standard vs RAW | **No** |

The index is a local SQLite database. New hashes are saved to Drive at every commit as `d_NNNNNN.npz` files.

## Shards, checkpoints and resume

- A shard holds about **1M tokens**: `MKB1 | u32 n_docs | n × (u32 len | utf-8 text)`, gzipped. It stores text, not token IDs.
- Each file is copied to a temporary name, checked (size and SHA-256), then renamed.
- A **commit** happens when a shard is written, or after about 5 minutes. It saves the dedup changes and unfinished documents, then `manifest.json` last. The manifest is the commit point.
- On restart, files that were never committed are deleted, all shard sizes are checked (SHA-256 for the last 3), and reading continues from the saved source position.
- A failing source is retried, then skipped for that session. A source that keeps under 0.3% of documents (after 3,000) is disabled.
- If RAM passes 78%, streams are closed and memory is freed; above 88% the run saves a checkpoint and stops.

```
MK_Enterprise_AI/
├── <Pipeline>/data/    <Pipeline>_main_000001.bin.gz …
├── <Pipeline>/state/   manifest.json, dedup deltas, SUMMARY.json
├── <Pipeline>/logs/
└── BPE/<Pipeline>/     separate tokenizer-training set
```

## Setup (Google Colab)

1. Create a Hugging Face **read** token in [Settings → Access Tokens](https://huggingface.co/settings/tokens).
2. In Colab, open **Secrets** (key icon), add `HF_TOKEN`, and enable notebook access. Never paste a token into a cell.
3. Accept the terms on the pages of gated datasets (for example The Stack and StarCoderData).
4. Open a notebook, e.g. `https://colab.research.google.com/github/mateenkhan989/mk-data-pipelines/blob/main/notebooks/english/MK_03_English_Pipeline.ipynb`
5. Run the install, login, core, config, self-test and preflight cells. All self-tests must pass.
6. Run once with `MODE = "SMOKE"`, then set `MODE = "FULL"` and run again.

For Urdu and Arabic, run notebook **A** and notebook **B** in separate Colab sessions. They split the source rows between them.

If Colab disconnects, run the setup cells again and then the **RUN** cell. It resumes from the manifest on Drive. Set `stop_after_min = 330` to checkpoint before Colab's time limit.

The notebooks need Google Colab and Drive. `requirements.txt` lists the Python packages; the notebooks install them themselves. Make sure your Drive has enough free space for a FULL run.

## Known limitations

- The Reasoning pipeline includes **validation and test splits** of ARC, OpenBookQA and the validation split of CommonsenseQA. Do not report scores on these benchmarks for a model trained on this data.
- Deduplication does not reach across workers or pipelines.
- Token targets use the Qwen tokenizer; counts with alif-tokenizer will differ.
- The dataset licenses of the sources still apply to the published datasets.

## Licenses

The code in this repository is MIT licensed. **The data is not covered by that license.** Each source dataset keeps its own license and terms; check them before redistributing or using the output. In particular, FineWeb-Edu-Ar is CC BY-NC 4.0 (non-commercial), Wikipedia text is CC BY-SA, and The Stack / StarCoderData have their own redistribution terms.

## Maintenance

```bash
python scripts/check_secrets.py   # run before every push
```
