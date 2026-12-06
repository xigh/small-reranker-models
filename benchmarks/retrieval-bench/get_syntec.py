#!/usr/bin/env python3
"""Download the Syntec retrieval set (French collective agreement, 90 articles, 100 questions) from Hugging Face
and write it in the format read by rag-banc.

The set declares no license, so it is not copied into this repository. Cite: Ciancone et al. 2024, "Extending the
Massive Text Embedding Benchmark to French", arXiv:2405.20468 (set prepared by Wikit AI).

Usage: get_syntec.py [folder]   (default: syntec)
Writes corpus.json: {"article-N.docx": {"title", "content"}} and questions.json: [{"q", "gold": "article-N.docx"}].
Python 3 standard library only.
"""
import json, sys, urllib.parse, urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
DATASET = "lyon-nlp/mteb-fr-retrieval-syntec-s2p"


def rows(config):
    offset = 0
    while True:
        url = API + "?" + urllib.parse.urlencode(
            {"dataset": DATASET, "config": config, "split": "test", "offset": offset, "length": 100})
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        for item in page["rows"]:
            yield item["row"]
        offset += len(page["rows"])
        if not page["rows"] or offset >= page["num_rows_total"]:
            return


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "syntec")
    folder.mkdir(parents=True, exist_ok=True)
    corpus = {f"{d['id']}.docx": {"title": d["title"], "content": d["content"]} for d in rows("documents")}
    questions = [{"q": q["Question"], "gold": q["Article"] + ".docx"} for q in rows("queries")]
    (folder / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    (folder / "questions.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    print(f"{len(corpus)} articles and {len(questions)} questions in {folder}/")


main()
