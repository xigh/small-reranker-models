#!/usr/bin/env python3
"""Summary of a rag-banc resultats.jsonl: accuracy per pair and per mode, then how well the reranker scores separate
the right passage from the others among the first 10 (AUC on the raw score, then on the gap to the first score of the
question). Output headers are in French, as in the result files: couple = pair, notes = scores, écart = gap."""
import json, sys
from collections import defaultdict

def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[(r["label"], r["mode"])].append(r)
print("couple\tmode\tR@1\tR@3\tR@6\tR@10\tMRR@30\tms/question")
for (label, mode), rs in by.items():
    n = len(rs)
    at = lambda k: 100 * sum(1 for r in rs if r["rank"] and r["rank"] <= k) / n
    mrr = sum(1 / r["rank"] for r in rs if r["rank"]) / n
    print(f"{label}\t{mode}\t{at(1):.0f} %\t{at(3):.0f} %\t{at(6):.0f} %\t{at(10):.0f} %\t{mrr:.3f}\t{sum(r['ms'] for r in rs)/n:.0f}")
print("\nnotes du reranker (10 premiers) : AUC brute, AUC écart au premier, écart médian 1er-2e, médiane bon / autres")
for (label, mode), rs in by.items():
    if mode != "rerank":
        continue
    pos, neg, gpos, gneg, gaps = [], [], [], [], []
    for r in rs:
        sc = [h for h in r["hits"] if h["score"] is not None]
        if len(sc) < 2:
            continue
        top = sc[0]["score"]
        gaps.append(sc[0]["score"] - sc[1]["score"])
        for h in sc:
            (pos if h["gold"] else neg).append(h["score"])
            (gpos if h["gold"] else gneg).append(h["score"] - top)
    med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
    print(f"{label}\t{rs[0]['reranker']}\tAUC {auc(pos, neg):.3f}\tAUC écart {auc(gpos, gneg):.3f}\técart 1-2 {med(gaps):.2f}\tbon {med(pos):.2f} / autres {med(neg):.2f}")
