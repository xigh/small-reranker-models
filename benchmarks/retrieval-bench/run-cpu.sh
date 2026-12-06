#!/bin/bash
# Replays the retrieval bench on one machine, CPU only, with two Herbert servers started by hand (no control service).
# Adapted from the script used on the Ryzen 7 5700G (there, the servers ran on the measured machine and the client on
# another one through an ssh tunnel; here, both run on the same machine, as in the counter-run of that machine).
#
# Usage: run-cpu.sh <herbert-jit-llama-serve> <models folder> <corpus folder> <output folder> [pairs...]
#   <models folder> holds the Hugging Face folders: Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B, embeddinggemma-2,
#   bge-reranker-v2-m3 (and LFM2.5-Embedding-350M, LFM2.5-ColBERT-350M, served by the public Herbert code from the
#   branch multi-modeles of herbert-jit-q4, commit 86410a8, on x86-64 only).
#   <corpus folder> holds syntec/{corpus,questions}.json (get_syntec.py) and bsard/{corpus,questions}.json.
#   pairs: label:embedding:reranker, default: qwen+qwen and gemma+bge; on x86-64, the LFM2.5 pairs too, for example
#   lfm+colbert:lfm2.5-embedding-350m:lfm2.5-colbert-350m.
# Settings as measured: --q4, --ctx 2048, depth 30 and 24 rerank candidates (set in rag-banc and mAIstrow).
set -u
B=$1; MODELS=$2; DATA=$3; OUT=$4; shift 4
PAIRS=${*:-qwen+qwen:qwen3-embedding-0.6b:qwen3-reranker-0.6b gemma+bge:embeddinggemma-2:bge-reranker-v2-m3}
BANC=${BANC:-$(dirname "$0")/build/release/rag-banc}   # cargo build --release --target-dir build
mkdir -p "$OUT"
dir() { case $1 in
  qwen3-embedding-0.6b) echo Qwen3-Embedding-0.6B;; qwen3-reranker-0.6b) echo Qwen3-Reranker-0.6B;;
  embeddinggemma-2) echo embeddinggemma-2;; bge-reranker-v2-m3) echo bge-reranker-v2-m3;;
  lfm2.5-embedding-350m) echo LFM2.5-Embedding-350M;; lfm2.5-colbert-350m) echo LFM2.5-ColBERT-350M;; esac; }
# Query and document prefixes: the first two as in the 5700G script; the EmbeddingGemma 2 ones are those of the model
# catalog of the control service (read again on 6 December 2026, not recorded in the result files).
prefix() { case $1 in
  lfm2.5-embedding-350m) echo "query: @@document: ";;
  qwen3-embedding-0.6b) printf 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:@@';;
  embeddinggemma-2) echo "task: search result | query: @@title: none | text: ";;
  *) echo "@@";; esac; }
for pair in $PAIRS; do
  IFS=: read label emb rr <<< "$pair"
  for corpus in syntec bsard; do
    tag=$label-$corpus
    "$B" "$MODELS/$(dir $emb)" --host 127.0.0.1 --port 18311 --ctx 2048 --alias $emb --q4 > "$OUT/$tag-emb.log" 2>&1 & p1=$!
    "$B" "$MODELS/$(dir $rr)" --host 127.0.0.1 --port 18312 --ctx 2048 --alias $rr --q4 > "$OUT/$tag-rr.log" 2>&1 & p2=$!
    until curl -s -o /dev/null -w "%{http_code}" -X POST -H "Content-Type: application/json" -d '{"input":["test"]}' http://127.0.0.1:18311/v1/embeddings | grep -q 200; do sleep 2; kill -0 $p1 || exit 1; done
    until curl -s -o /dev/null -w "%{http_code}" -X POST -H "Content-Type: application/json" -d '{"query":"q","documents":["a","b"]}' http://127.0.0.1:18312/v1/rerank | grep -q 200; do sleep 2; kill -0 $p2 || exit 1; done
    p=$(prefix $emb)
    RAG_EMBED_URL=http://127.0.0.1:18311 RAG_EMBED_MODEL=$emb RAG_QUERY_PREFIX="${p%%@@*}" RAG_DOC_PREFIX="${p#*@@}" \
    RAG_RERANK_URL=http://127.0.0.1:18312 RAG_RERANK_MODEL=$rr \
      "$BANC" - "$OUT/ws/$emb-$corpus" "$DATA/$corpus/corpus.json" "$DATA/$corpus/questions.json" $label "$OUT/resultats-$corpus.jsonl" 2>&1 | tee "$OUT/$tag.log"
    kill $p1 $p2; wait $p1 $p2 2>/dev/null
  done
done
for corpus in syntec bsard; do python3 "$(dirname "$0")/analyse.py" "$OUT/resultats-$corpus.jsonl" > "$OUT/analyse-$corpus.txt"; done
