# Benchmarks

Benchmarks run on the rerankers listed in this repository, with their code, their raw results and their method. They go with the article series "RAG sur petites machines" (RAG on small machines) on [philippe-anel.fr](https://philippe-anel.fr) and with [Herbert](https://github.com/xigh/herbert-jit-q4), the inference engine that served the models.

## Benchmarks

| Benchmark | Folder | What it measures |
|---|---|---|
| Retrieval bench, 24 November 2026 | [`retrieval-bench/`](retrieval-bench/) (code), [`results/2026-11-24/`](results/2026-11-24/) (results) | How often the document search of a RAG puts the right passage first, in the first 3, 6 or 10, on two public question sets, once the reranker has sorted the first 24 candidates again; the time per question and per reranker call; how well the reranker scores separate the right passage from the others. |

The same bench measured the embedding models ([small-embedding-models](https://github.com/xigh/small-embedding-models)) and the rerankers (this repository). Each run writes one line per question and per mode. The `rerank` lines are here, in `resultats-rerank.jsonl`; the `bm25` and `dense` lines are in the embedding repository, in `resultats-bm25-dense.jsonl`. The code, the analysis files (`analyse.txt`, all three modes) and the logs are in both repositories, so that each one stands alone. [`results/2026-11-24/SHA256SUMS-full-results.txt`](results/2026-11-24/SHA256SUMS-full-results.txt) gives the SHA-256 of each full file before the split.

LFM2.5-ColBERT-350M served as a reranker in this bench (late interaction, MaxSim over the tokens). Hugging Face tags it for sentence similarity, so it is listed in the embedding catalog, not in this one.

## Machines

| Machine | Processor | Memory | OS | Engine and settings |
|---|---|---|---|---|
| Apple MacBook | Apple M1 | 8 GB | macOS | Herbert Metal servers, Q4 |
| Desktop PC | AMD Ryzen 7 5700G (8 cores, 16 threads, AVX2, no AVX-VNNI, no AVX-512) | about 121 GB visible | Linux | `herbert-jit-llama-serve`, Q4, `--ctx 2048`, 8 worker threads |
| Desktop PC | AMD Ryzen 5 5500GT (6 cores, 12 threads, AVX2, no AVX-VNNI, no AVX-512) | 16 GB | Windows 11 | `herbert-jit-llama-serve`, Q4, 6 worker threads, AVX2 kernel without VNNI |
| Laptop | Intel Core Ultra 7 258V (4 P cores and 4 LP E cores, 8 threads, AVX2 and AVX-VNNI, no AVX-512) | 32 GB | Windows | `herbert-jit-llama-serve`, Q4, 4 worker threads, AVX-VNNI kernel, on mains power |

No graphics card was used on the three PCs: the engine is the CPU version of Herbert, the one that writes its own machine code when it loads the model (JIT). The Mac uses its integrated GPU through Metal.

Versions of the code measured:

- Bench client (`rag-banc`): the sources in [`retrieval-bench/`](retrieval-bench/), linked to the search code of mAIstrow, commit `c72037f` (23 November 2026) on the two Windows PCs, where the same binary ran (SHA-256 `efc034cb78af6ccab00b96ff671d2aeab1ecd6a3ecfa76ce516d8426473a944c`). On the Mac and on the Ryzen 7 5700G, the binary was built from a working copy of mAIstrow of the same days, commit not recorded. On the Mac, the BSARD runs used a second build that reads the `passages` field; Syntec does not use that field.
- Engine on the Windows PCs, run `a-qwen-gemma`: `herbert-jit-llama-serve.exe` of 23 November 2026, SHA-256 `5e408073e865afb164200111ee05217000b676ac88f5858b4b06e5d02fec947e`. Run `b-lfm`: SHA-256 `668748080b41f30acd7ec82577920be7a383291914709ea18c232e6065ac6ee2`, which adds the CPU port of LFM2.5-Embedding and LFM2.5-ColBERT.
- Engine on the Ryzen 7 5700G: `herbert-jit-llama-serve` from the branch with the LFM2.5 CPU port, commit `8accb8f`.
- Engine on the Mac: the Herbert Metal servers of the same period. Their version is not recorded in the result files.

These engine builds are development builds, identified by the SHA-256 and commits above; none of them is published as such. The public Herbert code now serves the six models of the bench on the CPU: [herbert-jit-q4](https://github.com/xigh/herbert-jit-q4), branch [`multi-modeles`](https://github.com/xigh/herbert-jit-q4/tree/multi-modeles), commit `86410a8` of 3 December 2026, serves Qwen3-Embedding, Qwen3-Reranker, EmbeddingGemma 2 and bge-reranker-v2-m3, and LFM2.5-Embedding-350M (`/v1/embeddings`) and LFM2.5-ColBERT-350M (`/v1/rerank`, MaxSim) on x86-64 only (AVX2 or AVX-512; AArch64 refuses them). Its README says this encoder was compiled for x86-64 from the branch, not run there. The branch `main` is still the release 0.1.0, commit `64024f2` of 15 November 2026, without the two LFM2.5 models.

## Method

### Data sets

- **Syntec**: [lyon-nlp/mteb-fr-retrieval-syntec-s2p](https://huggingface.co/datasets/lyon-nlp/mteb-fr-retrieval-syntec-s2p), the French collective agreement of the Syntec sector from MTEB-French: 90 articles, 100 questions, one right article per question. The bench splits each article into one passage per line: 137 passages. The set declares no license, so it is not copied here: [`retrieval-bench/get_syntec.py`](retrieval-bench/get_syntec.py) downloads it and writes it in the bench format. Run on 6 December 2026, it gave files identical to the ones measured, byte for byte (SHA-256 `fb0565ef1621c175bc025262d04e2379305d4fefeb890c8f12e47d3dd1a15cbd` for `corpus.json`, `de8046b807144f7e665265b2c33854f860bef5447cd6edb3bf5ec0bdc02c185e` for `questions.json`). Cite: Ciancone et al. 2024, "Extending the Massive Text Embedding Benchmark to French", arXiv:2405.20468.
- **BSARD**: [maastrichtlawtech/bsard](https://huggingface.co/datasets/maastrichtlawtech/bsard), Belgian statutory articles and 222 questions asked by citizens, in their own words, license CC BY-NC-SA 4.0. The bench uses the 222 test questions and a subset of the corpus: 127 codes and 2,561 articles, which contain every one of the 1,061 articles cited as answers. The index cuts them into 3,656 passages. A question counts as answered when any of its reference articles is found. The script that chose the subset was not kept, so the prepared files are copied here as measured, in [`retrieval-bench/datasets/bsard/`](retrieval-bench/datasets/bsard/), under the same license (see the `NOTICE.md` there). Scores on this subset do not compare with published BSARD scores on the full corpus.

### Modes and metrics

The bench calls the real search code of mAIstrow (`doc_index::update`, then `doc_index::search`), not a simplified copy. The only difference with the application: the text of the documents comes from `corpus.json` instead of the file reader. Each question goes through three modes:

- `bm25`: words only (BM25).
- `dense`: BM25 and the embedding model, the two rankings merged by reciprocal rank fusion (RRF).
- `rerank`: the same, then the reranker reads the question with each of the first 24 candidates and sorts them again.

Search depth 30. For each mode: R@1, R@3, R@6, R@10 (share of questions whose right passage is in the first 1, 3, 6 or 10), MRR@30 (mean of 1/rank, 0 when the right passage is not in the first 30), and milliseconds per question measured by the client. The indexing time is the `index :` line of each log: the time to embed every passage once.

### Pairs

| Label | Embedding model | Reranker |
|---|---|---|
| `qwen+qwen` | Qwen/Qwen3-Embedding-0.6B | Qwen/Qwen3-Reranker-0.6B |
| `qwen+colbert` | Qwen/Qwen3-Embedding-0.6B | LiquidAI/LFM2.5-ColBERT-350M |
| `lfm+colbert` | LiquidAI/LFM2.5-Embedding-350M | LiquidAI/LFM2.5-ColBERT-350M |
| `lfm+qwen` | LiquidAI/LFM2.5-Embedding-350M | Qwen/Qwen3-Reranker-0.6B |
| `gemma+bge` | google/embeddinggemma-2 | BAAI/bge-reranker-v2-m3 |

All models in Q4 (4-bit weights). Query and document prefixes: `query: ` and `document: ` for LFM2.5-Embedding; the Qwen3-Embedding instruction (`Instruct: Given a web search query, retrieve relevant passages that answer the query` then `Query:`) for queries only; `task: search result | query: ` and `title: none | text: ` for EmbeddingGemma 2. When two pairs share an embedding model, the second one reuses the index of the first ("0 vectorisés" in its log): that line is not an indexing time.

### How the runs went

- Mac, Ryzen 5 5500GT and Core Ultra 7 258V: a local control service starts the Herbert servers, and `rag-banc` reads their addresses from it (`<control>` argument). That service is not public. The client ran on the measured machine itself, so the times hold no network.
- Ryzen 7 5700G: the two Herbert servers were started by hand and `rag-banc` reached them through the `RAG_EMBED_URL` and `RAG_RERANK_URL` variables, with the client on another machine through an ssh tunnel. Its times per question are therefore not publishable. A counter-run with the client on the 5700G itself (`client-local/`, `lfm+colbert` on Syntec) measured the tunnel: 2,332 ms compared to 2,620 ms per question in `rerank` mode, 17 ms compared to 232 ms in `dense` mode.
- A chat model was loaded during the runs but did not work: LFM2.5-350M on the Mac for the four Liquid AI and Qwen3 pairs and LFM3 1.7B for `gemma+bge`, Gemma 4 E2B in run `a-qwen-gemma` and LFM2.5-350M in run `b-lfm` on the Windows PCs. It counts in the memory of the whole set, not in the times.
- One run per configuration, no repetition.

### How to run it again

On the CPU, with public Herbert and the mAIstrow commit above: `qwen+qwen` and `gemma+bge`, and the three LFM2.5 pairs (`qwen+colbert`, `lfm+colbert`, `lfm+qwen`) on x86-64 only. mAIstrow is not public: the bench sources are here so that the calls can be read, but they cannot be built without it. Herbert, the models, the two question sets and the raw results are public.

1. Build Herbert from the branch `multi-modeles` of [herbert-jit-q4](https://github.com/xigh/herbert-jit-q4) (`herbert-jit-llama-serve`): `git clone -b multi-modeles https://github.com/xigh/herbert-jit-q4`, or `git checkout 86410a8`; `main` (0.1.0) doesn't serve the LFM2.5 models. With access to mAIstrow, put it at commit `c72037f80f1604cc2bbc8eee93aa93f2a0fac126` in `benchmarks/mAIstrow` (next to `retrieval-bench/`, as [`Cargo.toml`](retrieval-bench/Cargo.toml) expects), then build the bench: `cd retrieval-bench && cargo build --release --target-dir build`.
2. Download the models from Hugging Face into one folder, and Syntec with `python3 get_syntec.py <data>/syntec`; copy `datasets/bsard/` to `<data>/bsard/`.
3. `./run-cpu.sh <herbert-jit-llama-serve> <models> <data> <output>`, then read `<output>/analyse-*.txt`.

[`run-cpu.sh`](retrieval-bench/run-cpu.sh) is adapted from the script of the Ryzen 7 5700G, with the client and the servers on the same machine. It was not run in this form; the server options it uses (`--host`, `--port`, `--ctx`, `--alias`, `--q4`) exist in the public code. Public Herbert is not the build that was measured, so the scores may differ by a few points, as between Metal and the CPU. For the LFM2.5 pairs, pass them to the script (`lfm+colbert:lfm2.5-embedding-350m:lfm2.5-colbert-350m`, for example) on an x86-64 CPU. The Mac runs need the Metal servers and the control service, which are not public.

The other tools: [`analyse.py`](retrieval-bench/analyse.py) rebuilds every `analyse.txt` from a `resultats.jsonl` (`python3 analyse.py resultats.jsonl`; on the split files of this repository it gives the `rerank` lines and the score separation); [`temps-serveur.py`](retrieval-bench/temps-serveur.py) reads the reranker times in a server log; [`memoire-synthese.py`](retrieval-bench/memoire-synthese.py) summarized the memory samples of the Windows PCs (the samples themselves are not copied here). Their output is in French, as in the result files: `couple` is the pair, `extraits` the passages, `vectorisés` embedded.

## Results

Raw files: `results/2026-11-24/<machine>/[<run>/]<corpus>/`, with `resultats-rerank.jsonl`, `analyse.txt` and one log per pair. In the logs, the machine names and the local paths were replaced. Besides: the Mac `gemma+bge.log` files are the bench lines cut out of a longer log; the `analyse.txt` and `temps-serveur-reranker.txt` of the Ryzen 7 5700G were computed on 6 December 2026 from its raw files with `analyse.py` and `temps-serveur.py`; the server times of run `a-qwen-gemma` were one file for both Windows PCs, split here per machine. Folders: `apple-m1-8gb-metal`, `ryzen7-5700g-cpu` (`client-via-ssh-tunnel`, `client-local`), `ryzen5-5500gt-16gb-cpu` and `core-ultra7-258v-32gb-cpu` (`a-qwen-gemma`, `b-lfm`), with the reranker server times (`temps-serveur-reranker.txt`) and the memory summaries (`memoire-synthese.txt`).

### Accuracy with the reranker

R@1 / R@3 / R@6 / R@10 in %, then MRR@30, in `rerank` mode (24 candidates). The three PCs give the same ranks: the Ryzen 5 5500GT and the Core Ultra 7 258V were compared line by line (same ranks, same first 10, same reranker scores), and the Ryzen 7 5700G gives the same figures in every `analyse.txt`. The `dense` line (no reranker) is the starting point.

| Corpus | Pair | Mac M1 (Metal) | CPU (all three PCs) |
|---|---|---|---|
| Syntec | `qwen+qwen`, dense only | 64 / 80 / 90 / 96, 0.741 | 66 / 82 / 90 / 95, 0.759 |
| Syntec | `qwen+qwen` | 66 / 87 / 95 / 96, 0.781 | 66 / 84 / 95 / 97, 0.775 |
| Syntec | `qwen+colbert` | 72 / 84 / 93 / 97, 0.797 | 69 / 83 / 94 / 98, 0.776 |
| Syntec | `lfm+colbert` | 71 / 84 / 94 / 97, 0.792 | 69 / 83 / 94 / 97, 0.776 |
| Syntec | `lfm+qwen` | 66 / 88 / 96 / 96, 0.783 | 66 / 85 / 96 / 97, 0.777 |
| Syntec | `gemma+bge` | 76 / 89 / 99 / 100, 0.843 | 76 / 90 / 99 / 100, 0.844 (not run on the 5700G) |
| BSARD | `qwen+qwen`, dense only | 35 / 50 / 62 / 67, 0.449 | 32 / 50 / 61 / 67, 0.432 |
| BSARD | `qwen+qwen` | 30 / 53 / 64 / 71, 0.441 | 30 / 52 / 61 / 70, 0.433 |
| BSARD | `qwen+colbert` | 32 / 51 / 63 / 71, 0.447 | 34 / 50 / 64 / 72, 0.455 |
| BSARD | `lfm+colbert` | 31 / 50 / 63 / 70, 0.437 | 33 / 51 / 61 / 71, 0.448 |
| BSARD | `lfm+qwen` | 31 / 50 / 64 / 70, 0.433 | 31 / 52 / 62 / 70, 0.436 |
| BSARD | `gemma+bge` | 40 / 55 / 67 / 73, 0.503 | 39 / 55 / 66 / 73, 0.495 (not run on the 5700G) |

On Syntec, the reranker adds 2 to 8 points in first place on the Mac with the Liquid AI and Qwen3 rerankers, 11 with bge-reranker-v2-m3. On BSARD, with the Liquid AI and Qwen3 rerankers, it lowers the first place by 1 to 5 points on the Mac (dense 32 to 35 %, rerank 30 to 32 %) and adds 1 to 4 points in the first 6 to 10. `gemma+bge` is the only pair where it helps on BSARD too: 31 % to 40 % in first place on the Mac, 31 % to 39 % on the CPU.

### Time per reranker call (server side)

Median time of one call that sorts 24 candidates, read in the server logs (`temps-serveur-reranker.txt`, quartiles there). This is the reference time for the reranker; the client time per question below adds BM25 and the embedding.

| Reranker | Corpus | Ryzen 7 5700G | Ryzen 5 5500GT | Core Ultra 7 258V |
|---|---|---|---|---|
| Qwen3-Reranker-0.6B | Syntec | not kept | 6.80 s / 7.03 s | 12.39 s / 12.53 s |
| Qwen3-Reranker-0.6B | BSARD | not kept | 7.66 s / 8.31 s | 13.57 s / 14.52 s |
| LFM2.5-ColBERT-350M | Syntec | 2.29 s | 3.00 s / 3.11 s | 5.70 s / 4.82 s |
| LFM2.5-ColBERT-350M | BSARD | not kept | 3.24 s / 3.51 s | 5.34 s / 5.80 s |
| bge-reranker-v2-m3 | Syntec | not run | 3.60 s | 6.19 s |
| bge-reranker-v2-m3 | BSARD | not run | 4.24 s | 7.04 s |

Two values: Qwen3-Reranker with `qwen+qwen` / `lfm+qwen`, ColBERT with `qwen+colbert` / `lfm+colbert`. Throughput on the Ryzen 5 5500GT: about 1,110 to 1,150 tokens/s for Qwen3-Reranker, 1,880 to 1,915 for ColBERT, 1,525 to 1,570 for bge (its tokenizer gives fewer tokens: about 5,600 to 6,500 per call, compared to 8,000 to 9,200 for Qwen3). The 5700G value comes from the local counter-run (`client-local/`, 101 calls including one two-document warm-up call); the server logs of its other runs stayed on the machine. No server time was recorded on the Mac.

### Time per question in `rerank` mode (client side, ms)

| Corpus | Pair | Mac M1 | Ryzen 5 5500GT | Core Ultra 7 258V |
|---|---|---|---|---|
| Syntec | `qwen+qwen` | 4,629 | 7,000 | 12,490 |
| Syntec | `qwen+colbert` | 2,004 | 3,085 | 5,745 |
| Syntec | `lfm+colbert` | 2,049 | 3,130 | 5,035 |
| Syntec | `lfm+qwen` | 4,757 | 7,108 | 12,667 |
| Syntec | `gemma+bge` | 2,048 | 3,613 | 6,235 |
| BSARD | `qwen+qwen` | 5,212 | 7,743 | 13,795 |
| BSARD | `qwen+colbert` | 2,344 | 3,324 | 5,629 |
| BSARD | `lfm+colbert` | 2,521 | 3,544 | 6,026 |
| BSARD | `lfm+qwen` | 5,440 | 8,307 | 14,677 |
| BSARD | `gemma+bge` | 2,589 | 4,270 | 7,212 |

Ryzen 7 5700G: 2,332 ms per question for `lfm+colbert` on Syntec with the local client; its other times went through an ssh tunnel and are not given here.

### What the reranker scores are worth

Can a RAG keep only the passages whose score is above a threshold, instead of a fixed number? `analyse.py` measures, among the first 10 candidates of each question, how well the score separates the right passage from the others (AUC: 0.5 is chance, 1 is perfect), on the raw score and on the gap to the first score of the same question.

| Reranker | Corpus | AUC raw, Mac | AUC gap, Mac | AUC raw, CPU | AUC gap, CPU |
|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B (`qwen+qwen`) | Syntec | 0.767 | 0.816 | 0.758 | 0.808 |
| Qwen3-Reranker-0.6B (`lfm+qwen`) | Syntec | 0.768 | 0.817 | 0.761 | 0.812 |
| LFM2.5-ColBERT-350M (`qwen+colbert`) | Syntec | 0.623 | 0.836 | 0.631 | 0.841 |
| LFM2.5-ColBERT-350M (`lfm+colbert`) | Syntec | 0.621 | 0.838 | 0.633 | 0.836 |
| bge-reranker-v2-m3 (`gemma+bge`) | Syntec | 0.794 | 0.831 | 0.793 | 0.830 |
| Qwen3-Reranker-0.6B (`qwen+qwen`) | BSARD | 0.678 | 0.650 | 0.677 | 0.655 |
| Qwen3-Reranker-0.6B (`lfm+qwen`) | BSARD | 0.684 | 0.643 | 0.688 | 0.651 |
| LFM2.5-ColBERT-350M (`qwen+colbert`) | BSARD | 0.570 | 0.552 | 0.581 | 0.558 |
| LFM2.5-ColBERT-350M (`lfm+colbert`) | BSARD | 0.582 | 0.564 | 0.582 | 0.565 |
| bge-reranker-v2-m3 (`gemma+bge`) | BSARD | 0.689 | 0.588 | 0.697 | 0.598 |

ColBERT adds, for each token of the question, its best similarity in the passage: small words always find a neighbour, so its raw scores sit close together (median gap between first and second: 0.11 on Syntec, 0.05 on BSARD, on the Mac). Its score becomes useful as a gap to the first on Syntec (AUC 0.84). Qwen3-Reranker answers yes or no, with a natural zero. On BSARD, no score separates the right passages well enough (AUC 0.55 to 0.70): on a small machine, keep a fixed number of first passages rather than cut at a threshold.

### Memory

Private memory of each server on the Windows PCs (`memoire-synthese.txt`, at rest to peak during the searches): Qwen3-Reranker-0.6B 1,242 to 1,259 MB, LFM2.5-ColBERT-350M 316 to 338 MB, bge-reranker-v2-m3 522 to 539 MB. On the Mac, bge-reranker-v2-m3 used 692 MB at rest (as reported by the memory sampler).

## Limits

- **Noise.** On Syntec, one point is one question; on BSARD, about two. The gaps between the four Liquid AI and Qwen3 pairs are in that noise: we name no winner between Liquid AI and Qwen3. `gemma+bge` stands out of it on BSARD: 40 % in first place on the Mac (39 % on the CPU) compared to 30 to 32 % for the four other pairs.
- **Easy and hard.** Syntec questions often reuse the words of the text; BSARD questions are written by citizens in their own words. The reranker helps on Syntec and, except bge-reranker-v2-m3, not in first place on BSARD.
- **BSARD subset.** 127 codes out of the full corpus, chosen to contain every answer: not comparable with published BSARD scores.
- **Metal compared to CPU.** The two engines give slightly different scores, so the results differ by 0 to 3 points between the Mac and the PCs. The three PCs agree with each other.
- **Times.** The server time per call is the reference for the reranker. The client time per question adds BM25, the embedding and the local relay of the service. The 5700G times per question went through an ssh tunnel and are not given here, except the local counter-run. One run per configuration.
- **Not public.** The engine builds measured are development builds, not published as such, and the control service is not published; the public branch `multi-modeles` of Herbert serves the six models on the CPU (the LFM2.5 ones on x86-64 only). See "How to run it again" for what public code covers.
