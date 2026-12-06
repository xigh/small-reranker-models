#!/usr/bin/env python3
"""Trims the Hugging Face API responses of the 23 November 2026 survey to the entries gen.py can keep for one role.
trim_data.py <MODE> <source dir> <destination dir>
MODE is llm, embedding or reranker. An entry is kept when its pipeline tag belongs to the role and it declares a
safetensors parameter count: gen.py drops every other entry, so the generated page is the same with the full or the
trimmed files. Every file is written, even when nothing is left in it (gen.py counts the org-*.json file names)."""
import glob, json, os, re, sys

MODE, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
PIPES = {"llm": {"text-generation", "image-text-to-text", "any-to-any"},
         "embedding": {"feature-extraction", "sentence-similarity"},
         "reranker": {"text-ranking"}}[MODE]

def keep(m):
    pipe = m.get("pipeline_tag") or (m.get("cardData") or {}).get("pipeline_tag") or ""
    ok = pipe in PIPES or (MODE == "reranker" and pipe == "text-classification"
                           and re.search(r"rerank|cross-encoder", m["id"], re.I))
    return bool(ok and (m.get("safetensors") or {}).get("total"))

os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(os.path.join(src, "org-*.json")) + glob.glob(os.path.join(src, "raw-*.json"))):
    d = [m for m in json.load(open(f)) if keep(m)]
    json.dump(d, open(os.path.join(dst, os.path.basename(f)), "w"), ensure_ascii=False)
