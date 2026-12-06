# Rerankers on Hugging Face

These catalogs go with [Herbert](https://github.com/xigh/herbert-jit-q4), the inference engine written by Philippe Anel, and with his web site [philippe-anel.fr](https://philippe-anel.fr), where the article series "RAG sur petites machines" (RAG on small machines) uses them. They list the rerankers published on Hugging Face. A reranker reads the question with each retrieved passage and sorts the passages again, more finely than the embedding search. The catalog was made to choose the reranker of a RAG pipeline that runs on a machine with 8 GB of RAM and no GPU.

## What is here

| File | Content |
| --- | --- |
| [`CATALOG.md`](CATALOG.md) | The main table: 37 models from the main publishers, without quantized copies and test repositories. Readable directly on github.com. |
| [`catalog/`](catalog/) | The 918 other repositories (fine-tunes and copies from other accounts, quantized versions, test repositories), split by size so that each file stays readable on github.com. |
| [`docs/index.html`](docs/index.html) | All 955 models in one page that sorts and filters. |
| `data/` | The Hugging Face survey of 23 November 2026. |
| `tools/` | The generator, which writes the Markdown and the HTML from `data/`. |

### Why an HTML page next to the Markdown

The Markdown is the catalog: it reads on github.com without anything else. The HTML page adds what a Markdown table can't do: sort by any column with a click on its header, combine filters (main publishers, quantized versions, recognized by Herbert, measured by us, open source, size) and search by name, publisher, architecture or license. GitHub shows the source of an HTML file, not the page: download it and open it in a browser, it needs no server and no network.

### GitHub Pages

This repository is private, and GitHub Pages isn't enabled on it. GitHub serves Pages from a private repository only on paid plans; the day the repository becomes public, Pages can serve the page as it is: Settings, Pages, deploy from the branch `main` and the folder `/docs`. The page is `docs/index.html`, self-contained, so nothing has to move.

## Why

On a machine with 8 GB of RAM and no GPU, the reranker runs on the CPU over every retrieved passage of every question, while it shares memory with the chat model, the embedding model and the index. Its size decides how many passages can be sorted in a reasonable time. This catalog lists what exists, who publishes it, under which license, and whether Herbert can already run it, so that the candidates to test can be picked from a complete list rather than from memory.

## Which models

The rule (decision of 6 December 2026) is on the **total** size, the parameters stored in the repository, which is what has to fit in memory:

- a model is in when its total is **4.0B or less**;
- a model announced as 4B is in up to **5.0B** in total. "Announced as 4B" means a plain `4B` in the name (not `A4B` nor `E4B`), or, in the model card, a base model whose name says `4B`;
- every other model above 4.0B is out, mixtures of experts included, whatever their active size;
- a model whose total is unknown is out. The survey gives the total of every repository with safetensors weights, and a repository without them isn't listed.

Model of the main table in by the 4B margin: Qwen/Qwen3-Reranker-4B (4.02B). 37 more are in [`catalog/2B-to-5B.md`](catalog/2B-to-5B.md). They are marked "4B margin" in the Total column. 70 repositories above the limit are left out, Qwen3-Reranker-8B among them. No model measured in our benchmarks is above the limit.

Also kept: pipeline tag `text-ranking`, or `text-classification` when the model name contains "rerank" or "cross-encoder", and a parameter count declared in the safetensors metadata. Training checkpoints (names with "step", "checkpoint", "stage", "ckpt", "intermediate") are dropped.

## Columns

- **Total**: the parameters stored in the repository, from its safetensors metadata. This is what has to fit in memory. Rule: a total of 4.0B or less, or 5.0B or less for a model announced as 4B (see "Which models"). "4B margin" marks a model in between 4.0B and 5.0B by that margin.
- **Effective / active**: the parameters used to compute one vector or one score. For a dense model, the same as the total; for a mixture of experts, the active parameters; "unknown" when no source gives it. The value is never estimated.
- **Source of the active size**:
  - `config.json: no experts`: the configuration declares no experts, so the model is dense. The survey data carries `model_type` and the expert counts of `config.json`, not the layer sizes, so an active size is never computed from it.
  - `config.json of base model` or `of derived repos`: the repository has no configuration in the survey data, and its architecture comes from its base model or from the repositories derived from it.
  - `model name`: the size announced by the name (A3B for active, E2B for effective). It is rounded.
  - `unknown`: a repository without configuration in the survey data (many sentence-transformers packagings), or a mixture of experts without a published active size.
- **Architecture**: `model_type` from `config.json`.
- **Herbert**: see below.
- **License**, with "(open)" for an open source license (see Filters). **Downloads** over 30 days and **creation date**, from the API.

In the main table, 2 rows out of 37 have an unknown effective or active size; 635 out of 955 in all, nearly all because the survey data has no `config.json` for them. Their total is known, and it bounds the active size.

## Herbert support

The Herbert column says whether the public Herbert code recognizes the architecture of the model when it loads it, and whether we measured the model ourselves:

- **recognized**: the `model_type` is one the loader accepts for this role: `qwen3` (Qwen3-Reranker: the yes and no logits of the language model head), `xlm-roberta` (`XLMRobertaForSequenceClassification`, the bge-reranker family) and, since 0.1.0, `qwen2` with a `1_LogitScore` module (mixedbread's mxbai-rerank v2). The survey data doesn't carry `modules.json`, so a `qwen2` reranker is marked recognized when its chat template is mixedbread's (the messages `query` and `document`); the label says "with its 1_LogitScore module". LFM2.5-ColBERT-350M, served on `/v1/rerank` by MaxSim on x86-64 only, is in the embedding catalog, under its Hugging Face pipeline tag.
- **measured**: the model ran in our own benchmarks for the article series: Qwen3-Reranker-0.6B and bge-reranker-v2-m3. See [Tests](#tests).
- **no**: the architecture isn't in the public code for this role. **unknown**: no `model_type` in the survey data.

Checked on 6 December 2026 in the public repository [herbert-jit-q4](https://github.com/xigh/herbert-jit-q4), branch [`multi-modeles`](https://github.com/xigh/herbert-jit-q4/tree/multi-modeles) at commit `86410a8` of 3 December 2026 (`src/engine/xlmr.rs`, `herbert-serve/src/qwen3.rs`, `herbert-serve/src/colbert.rs`). The branch `main` is still the release 0.1.0, commit `64024f2` of 15 November 2026, without the `qwen2` rerankers nor ColBERT. The Herbert README says mxbai-rerank-base-v2 is read by the code, not run for this release. Only herbert-jit-q4 was searched for embedding and reranker architectures: the configuration code of herbert-rs and of the Qwen3.5 repositories knows chat architectures, and the four `*-bench` repositories hold benchmarks without a model loader. Recognized means the loader accepts the architecture, not that this particular model was validated. ModernBERT and BERT cross-encoders aren't in the public code for this role. Qwen3-VL-Reranker (`qwen3_vl`) is marked "unknown": the code that picks the head of a Qwen model (`herbert-serve/src/qwen3.rs`) can route a `qwen3_vl` reranker to its reranker head, but the Herbert README doesn't list it and we didn't check it.

## Known gaps

- The survey is a snapshot of 23 November 2026. A model published later isn't here.
- The survey covers the complete model list of 52 publishers, plus the first 1,000 models by downloads and by trending score for each pipeline tag. A model from another publisher outside these lists is missing.
- A repository without safetensors (GGUF or ONNX only, for example) doesn't appear.

## How the survey was made

The public Hugging Face API was queried on 23 November 2026, in two passes:

- the first 1,000 models by downloads, then by trending score, for the pipeline tags `text-generation`, `image-text-to-text`, `feature-extraction`, `sentence-similarity` and `text-ranking` (files `data/hf-2026-11-23/raw-*.json`);
- the complete model list of 52 publishers (Qwen, Google, Meta, Hugging Face, LiquidAI, IBM, Microsoft, Allen AI, Mistral, NVIDIA, BAAI, Jina and others; files `data/hf-2026-11-23/org-*.json`).

The same survey feeds the chat model, embedding and reranker catalogs. The script that ran these queries isn't included; the files are the API responses. An id found in several files is merged: one copy often carries `config` when another doesn't.

## Filters of the HTML page

- Main publishers only (on by default): hides the fine-tunes and copies from other accounts.
- Without quantized versions (on by default): hides GGUF, AWQ, GPTQ, FP8, MLX, ONNX and similar repositories, by name or by the `base_model:quantized:` tag.
- Recognized by Herbert, measured in our benchmarks, mixture of experts only.
- Open source only: licenses approved by the OSI, public domain, and open licenses without use restrictions (CC BY, CC BY-SA, OpenMDW, CDLA permissive, ODC-BY). Excluded: NC and ND licenses, RAIL and OpenRAIL, the Llama, Gemma and LFM licenses, and missing or unknown licenses. This is the license declared on Hugging Face, not a legal reading.
- Effective or active size (the total when the active size is unknown), and free text search.

Test and placeholder repositories (names with "test", "random", "dummy", "debug") are marked as "other" and left out of `CATALOG.md`.

## Regenerating

```sh
sh tools/regenerate.sh
```

This runs `MODE=reranker python3 tools/gen.py`, which rebuilds `CATALOG.md`, `catalog/*.md` and `docs/index.html` from `data/`, offline, with Python 3 and its standard library only. The same generator, with another `MODE`, builds the chat model and reranker catalogs. The page template is `tools/template.html`. The files in `data/hf-2026-11-23/` are trimmed copies of the API responses: only the entries kept by the `text-ranking` and `text-classification` pipeline tags and with a safetensors parameter count remain, since the generator drops every other entry (`tools/trim_data.py` did the trimming). All 52 `org-*.json` files are kept, even when empty, because the generator counts them.

## Tests

The tests go with the article series "RAG sur petites machines" (RAG on small machines) on [philippe-anel.fr](https://philippe-anel.fr) and with [Herbert](https://github.com/xigh/herbert-jit-q4). Code, raw results and the full method: [`benchmarks/`](benchmarks/).

### What was tested

A retrieval bench: how often the document search of a RAG puts the right passage first, in the first 3, 6 or 10, once a reranker has sorted the first 24 candidates again, on two public French question sets, and what it costs in time and memory. Three rerankers, each paired with an embedding model: Qwen3-Reranker-0.6B, LFM2.5-ColBERT-350M (Liquid AI, listed in the embedding catalog) and bge-reranker-v2-m3 (BAAI). Four machines: a MacBook with an Apple M1 and 8 GB (Metal), and three PCs on the CPU only, an AMD Ryzen 7 5700G, an AMD Ryzen 5 5500GT with 16 GB and an Intel Core Ultra 7 258V with 32 GB, all with AVX2 and without AVX-512, running the JIT CPU version of Herbert in Q4. The embedding models have their own repository: [small-embedding-models](https://github.com/xigh/small-embedding-models).

### Why

To choose the search models of a RAG that runs on a machine with 8 GB of RAM and no graphics card. The reranker is the costly step: it reads the question with each candidate, at every question. The bench answers three questions: does the reranker put the right passage higher than the embedding alone, how many seconds does it cost per question on a CPU, and can its score be used as a threshold to keep only the good passages.

### How

The bench calls the real search code of mAIstrow (`doc_index::update` then `doc_index::search`), on two public sets: Syntec (MTEB-French, 90 articles of a collective agreement, 100 questions, easy) and BSARD (Belgian law, a subset of 2,561 articles cut into 3,656 passages, 222 questions from citizens, hard). Each question runs in three modes: words only (BM25), words and meaning (BM25 and the embedding, merged by reciprocal rank fusion), and fine sorting (the reranker sorts the first 24 candidates again). Metrics: R@1, R@3, R@6, R@10, MRR@30, milliseconds per question on the client, seconds per reranker call on the server, and how well the scores separate the right passage from the others among the first 10 (AUC on the raw score and on the gap to the first). All models in Q4, search depth 30, one run per configuration, on 24 November 2026.

### Results

R@1 / R@6 in %, mode `rerank`, with the median server time of one call (24 candidates) on Syntec:

| Pair (embedding + reranker) | Syntec, Mac M1 | Syntec, CPU | BSARD, Mac M1 | BSARD, CPU | One call, Ryzen 5 5500GT / Core Ultra 7 258V |
|---|---|---|---|---|---|
| Qwen3-Embedding + Qwen3-Reranker | 66 / 95 | 66 / 95 | 30 / 64 | 30 / 61 | 6.80 s / 12.39 s |
| Qwen3-Embedding + LFM2.5-ColBERT | 72 / 93 | 69 / 94 | 32 / 63 | 34 / 64 | 3.00 s / 5.70 s |
| LFM2.5-Embedding + LFM2.5-ColBERT | 71 / 94 | 69 / 94 | 31 / 63 | 33 / 61 | 3.11 s / 4.82 s |
| LFM2.5-Embedding + Qwen3-Reranker | 66 / 96 | 66 / 96 | 31 / 64 | 31 / 62 | 7.03 s / 12.53 s |
| EmbeddingGemma 2 + bge-reranker-v2-m3 | 76 / 99 | 76 / 99 | 40 / 67 | 39 / 66 | 3.60 s / 6.19 s |

The three PCs give the same ranks. On the Ryzen 7 5700G, one LFM2.5-ColBERT call takes 2.29 s. On the Mac, a question in `rerank` mode takes 2,004 to 2,589 ms with ColBERT or bge and 4,629 to 5,440 ms with Qwen3-Reranker, BM25 and embedding included. Private memory of the server on the CPU: 1,242 to 1,259 MB for Qwen3-Reranker-0.6B, 316 to 338 MB for LFM2.5-ColBERT-350M, 522 to 539 MB for bge-reranker-v2-m3. EmbeddingGemma 2 with bge-reranker-v2-m3 is clearly ahead on BSARD, and it is the only pair whose reranker raises the first place there (31 % to 40 % on the Mac). With the Liquid AI and Qwen3 rerankers, the first place on BSARD drops by 1 to 5 points compared to the embedding alone. On BSARD, no reranker score separates the right passages well enough to cut at a threshold (AUC 0.55 to 0.70): keep a fixed number of first passages.

### Limits

- On Syntec, one point is one question; on BSARD, about two. The gaps between the four Liquid AI and Qwen3 pairs are in that noise: no winner between Liquid AI and Qwen3.
- Syntec is easy, BSARD is hard. The BSARD subset does not compare with published scores on the full corpus.
- The server time per call is the reference; the client time per question adds BM25, the embedding and the local relay. On the Ryzen 7 5700G, the client went through an ssh tunnel; only a local counter-run is given. Metal and the CPU differ by 0 to 3 points.
- The engine builds measured are development builds, identified by their SHA-256 in [`benchmarks/`](benchmarks/). The public code (herbert-jit-q4, branch `multi-modeles`, `86410a8`) now serves the three rerankers on the CPU, LFM2.5-ColBERT on x86-64 only: see [`benchmarks/`](benchmarks/) to run the bench again.

## Benchmarks

The benchmarks run on these models, with their code, results and method, are in [`benchmarks/`](benchmarks/).
