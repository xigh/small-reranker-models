#!/usr/bin/env python3
"""Temps serveur des appels reranker d'un engine-reranker.log, dans l'ordre du journal, par étape du banc.

Reconnaît les lignes « [req N] rerank: 24 documents, T tokens, X s (… engine Y s) » (Qwen3-Reranker, bge)
et « [req N] rerank (MaxSim): 24 documents, … » (LFM2.5-ColBERT). Un bloc commence à chaque chargement de modèle
(« Qwen3 reranker », « XLM-RoBERTa (Reranker) loaded », « (ColBERT, MaxSim) loaded »). Le service ne relance pas le
reranker quand seul l'embedding change (qwen+colbert puis lfm+colbert) : avec --n Q, un bloc est découpé en tranches
de Q appels (Q = nombre de questions du corpus : un appel par question en mode rerank) ; avec --n 100,222, la
plus petite tranche qui divise exactement le bloc.
Usage : _temps-serveur.py engine-reranker.log [--n 100,222]"""
import re, sys, statistics as st
args = sys.argv[1:]
n = None
if "--n" in args:
    i = args.index("--n"); n = [int(x) for x in args[i + 1].split(",")]; del args[i:i + 2]
blocks, cur = [], None
for line in open(args[0], encoding="utf-8", errors="replace"):
    model = None
    if "Qwen3 reranker" in line:
        model = "qwen3-reranker-0.6b"
    elif "XLM-RoBERTa (Reranker) loaded" in line:
        model = "bge-reranker-v2-m3"
    elif "(ColBERT, MaxSim) loaded" in line:
        model = "lfm2.5-colbert-350m"
    if model:
        cur = {"model": model, "s": [], "tok": []}
        blocks.append(cur)
    m = re.search(r"rerank(?: \(MaxSim\))?: (\d+) documents, (\d+) tokens, ([\d.]+) s", line)
    if m and cur is not None:
        cur["s"].append(float(m.group(3))); cur["tok"].append(int(m.group(2)))
for b in blocks:
    if not b["s"]:
        continue
    step = min([q for q in (n or []) if len(b["s"]) % q == 0] or [len(b["s"])])
    for k in range(0, len(b["s"]), step):
        s, tok = b["s"][k:k + step], b["tok"][k:k + step]
        q = st.quantiles(s, n=4) if len(s) > 1 else [s[0]] * 3
        print(f"{b['model']}\t{len(s)} appels\tmédiane {st.median(s):.2f} s (q1 {q[0]:.2f}, q3 {q[2]:.2f})\ttokens médians {st.median(tok):.0f}\t{sum(tok)/sum(s):.0f} tokens/s")
