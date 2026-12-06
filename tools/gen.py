#!/usr/bin/env python3
"""Builds the catalog of one role from the Hugging Face survey of 23 November 2026 (data/hf-2026-11-23/*.json):
the Markdown tables (CATALOG.md, and catalog/*.md for the long lists) and the sortable page docs/index.html.

MODE=llm|embedding|reranker python3 tools/gen.py

Offline, Python 3 standard library only. The same file serves the three repositories; MODE picks the role.
In every mode only the models whose total stored size is 4B or less are kept, 5.0B for the models announced as 4B
(rule in the README)."""
import glob, html, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data", "hf-2026-11-23")
MODE = os.environ.get("MODE", "llm")
SURVEY = "23 November 2026"
LIMIT_B = 4.0   # largest total stored size kept, in billions
MARGIN_B = 5.0  # largest total kept for a model announced as 4B (Qwen3.5-4B stores 4.66B, gemma-3-4b 4.30B)
# Exception decided on 6 December 2026: above the 5.0B limit but kept, the reference model of our benchmarks.
# Every other model above the limit is left out, Gemma 4 E4B (8.0B in total) included.
EXCEPTIONS = {"google/gemma-4-E2B-it"}
EXCEPTION_NOTE = ("Gemma 4 E2B is kept as an exception: 5.12B parameters in total, above the 5.0B limit, but 2.3B effective. "
                  "It is the reference model of our benchmarks. Gemma 4 E4B (8.0B in total) is left out.")

PUB = sorted({os.path.basename(f)[4:-5] for f in glob.glob(f"{DATA}/org-*.json")})
KIND = {"llm": {"text-generation": "text", "image-text-to-text": "text + image", "any-to-any": "text + image"},
        "embedding": {"feature-extraction": "embedding", "sentence-similarity": "embedding"},
        "reranker": {"text-ranking": "reranker"}}[MODE]

# ---------------------------------------------------------------- Herbert
# Architectures (`model_type` of config.json) the public Herbert code recognizes when it loads a model, checked on
# 6 December 2026 in github.com/xigh/herbert-jit-q4, branch multi-modeles at 86410a8 (3 December 2026; `main` is still
# 0.1.0, 64024f2), in src/core/config.rs, src/engine/vision*.rs, src/engine/xlmr.rs, src/engine/embed_gemma.rs,
# src/engine/lfm2enc.rs, herbert-serve/src/qwen3.rs and herbert-serve/src/colbert.rs, and in github.com/xigh/herbert-rs
# at 44c9a83 (crates/core/src/config.rs). The other public herbert-* repositories read a subset (Qwen3.5) or a single model.
HERBERT_CHECKED = "6 December 2026"
HERBERT_TEXT = {"qwen2", "qwen3", "qwen3_moe", "qwen3_vl", "qwen3_vl_text", "qwen3_vl_moe", "qwen3_vl_moe_text",
                "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "smollm3",
                "gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text",
                "ministral3", "mistral3", "mistral", "mixtral", "granite", "granitemoe", "granitemoehybrid",
                "lfm2", "lfm2_moe", "lfm3", "lfm3_vl", "llama", "apertus", "nemotron"}
HERBERT_VISION = {"gemma4", "gemma4_unified", "qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe", "lfm3_vl", "mistral3"}
HERBERT_EMBEDDING = {"qwen3", "xlm-roberta", "embedding_gemma2"}
HERBERT_RERANKER = {"qwen3", "xlm-roberta"}
# Added in the branch multi-modeles, read by the code but with a restriction the column states.
UNCHECKED = "output not yet compared with transformers"
TEXT_NOTE = {"apertus": "x86-64 only, " + UNCHECKED, "nemotron": "x86-64 only, " + UNCHECKED,
             "llama": "plain RoPE only, " + UNCHECKED}
# Llama 3.1 to 3.3 declare a scaled RoPE (rope_type "llama3"), which the loader refuses. The survey data carries no
# rope_scaling, so the family is told by the name of the model or of its base model.
LLAMA3 = re.compile(r"llama-?3\.[1-9]", re.I)
# Models run in our own benchmarks (any engine), as published on Hugging Face.
# Models run in our own benchmarks (any engine), as published on Hugging Face.
MEASURED = {"llm": {"LiquidAI/LFM3-1.7B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-1.7B",
                    "google/gemma-4-E2B-it", "HuggingFaceTB/SmolLM3-3B"},
            "embedding": {"LiquidAI/LFM2.5-Embedding-350M", "LiquidAI/LFM2.5-ColBERT-350M",
                          "Qwen/Qwen3-Embedding-0.6B", "google/embeddinggemma-2"},
            "reranker": {"Qwen/Qwen3-Reranker-0.6B", "BAAI/bge-reranker-v2-m3"}}[MODE]

def herbert(r):
    """(h, note). h: 2 recognized, 1 text part only, 0 not recognized, None architecture unknown. note: a restriction."""
    k, mt = r["k"], r["mt"]
    if not mt:
        return None, ""
    if k == "text" or (k == "text + image" and mt not in HERBERT_VISION):
        if mt == "llama" and (LLAMA3.search(r["id"]) or LLAMA3.search(r["base"])):
            return 0, "Llama 3 scaled RoPE, told by the name"
        h = 2 if k == "text" else 1
        return (h, TEXT_NOTE.get(mt, "")) if mt in HERBERT_TEXT else (0, "")
    if k == "text + image":
        return 2, ""
    arch = r["arch"]
    if k == "embedding":
        if mt == "lfm2" and "Lfm2BidirectionalModel" in arch:
            return 2, ("served on /v1/rerank by MaxSim, x86-64 only" if r["colbert"] else "x86-64 only")
        if mt == "qwen3_vl" and "Qwen3VLForConditionalGeneration" in arch and re.search(r"embedding", r["id"] + r["base"], re.I):
            return 1, "last token pooling"
        return (2, "") if mt in HERBERT_EMBEDDING else (0, "")
    if mt == "qwen3_vl":
        # herbert-serve/src/qwen3.rs lets a qwen3_vl reranker reach its reranker head (CrossEncoder packaging or a
        # name with "reranker"), with the chat template's prompt; the Herbert README doesn't list it, and it wasn't run.
        return None, "qwen3_vl reranker: not listed in the Herbert README, not checked"
    if mt == "qwen2":
        # A causal reranker on qwen2 is served only with a 1_LogitScore module (mxbai-rerank v2), which the survey
        # data doesn't carry: told by mixedbread's prompt (the messages "query" and "document") in its chat template.
        return (2, "with its 1_LogitScore module") if r["flat"] else (0, "")
    return (2, "") if mt in HERBERT_RERANKER else (0, "")

def herbert_label(h, note, measured):
    s = {2: "recognized", 1: "text part only", 0: "no", None: "unknown"}[h] + (f" ({note})" if note else "")
    if measured:
        return s + ", measured" if h in (1, 2) else "measured, not in public Herbert"
    return s

# ---------------------------------------------------------------- filters (heuristics on names)
OTHER = re.compile(r"draft|assistant|eagle|mtp|medusa|specul|guard|shield|safety|reward|prm\b|-rm\b|judge|verifier|math|coder|code|ocr|asr|tts|audio|speech|translat|med|bio|chem|sql|function|lora|adapter|sft|dpo|rlhf|kto|grpo|test|tiny-random|random|dummy|debug|embed|rerank|classif|caption|ground|nemoguard|retriev|search|agent|web|gui|ui-|summar|story|roleplay|uncensored|abliter|merge|distill-?\d*$|florence|parse|docling|blip|nougat|layout|table|chart|doc|vqa|depth|segment|detect|cosmos|robot|vla|siglip|clip|encoder|dspark|tree|ubtree|pard|ignorance|intervention|dense_|stdmoe|caprl|recon2reason|rlpr|simplesd|spec\b|-spec|dlm|janus|coda|cxr|hermes|reader-lm|udop|rita|swash|switch|baseline|filtered|annealing|pretrain|dflash|lookahead|hydra|ahn-|for-|magpie|attribution|video|diffusion|paligemma", re.I)
THINK = re.compile(r"think|reason|-r1|r1-|qwq", re.I)
INSTR = re.compile(r"instruct|(^|[-_])it([-_]|$)|chat", re.I)
SIZE = re.compile(r"(?<![a-z])[EA]?\d+(?:\.\d+)?[bm](?![a-z])|(?<![a-z])(?:nano|micro|mini|tiny|small|medium|base|large|xl)(?![a-z])", re.I)
SUFFIX = re.compile(r"^(?:[-_.](?:base|instruct|it|chat|thinking|think|reasoning|pt|hf|bf16|fp16|fp32|\d{4}|v\d+(?:\.\d+)*|a\d+(?:\.\d+)?[bm]|preview|deduped|e\d+[bm]|\d+k))*$", re.I)
QUANT = re.compile(r"gguf|awq|gptq|int4|int8|fp8|nvfp4|bnb|4bit|8bit|mlx|onnx|exl2|-ct$|w4a16|w8a8|quant", re.I)
CKPT = re.compile(r"step|checkpoint|stage|ckpt|intermediate", re.I)

def shaped_like_release(name, params_m):
    """A name of the form family-size[-variant], and a parameter count consistent with the announced size."""
    ms = list(SIZE.finditer(name))
    if not ms or not SUFFIX.match(name[ms[-1].end():]):
        return False
    m = re.search(r"(?<![a-z])E?(\d+(?:\.\d+)?)([bm])(?![a-z])", name, re.I)
    if m and params_m < 0.4 * float(m.group(1)) * (1000 if m.group(2).lower() == "b" else 1):
        return False
    return True

def variant(mid, base, params_m):
    name = mid.split("/")[-1]
    if OTHER.search(name) or not shaped_like_release(name, params_m):
        return "other"
    if THINK.search(name):
        return "reasoning"
    if INSTR.search(name):
        return "instruct"
    if not base:
        return "base"
    if base.split("/")[0].lower() == mid.split("/")[0].lower():
        return "instruct"  # in-house post-training of a base model (Qwen3-4B, hybrid thinking)
    return "other"  # a fine-tune of another publisher's model

# Open source: OSI approved, public domain, and open content or model licenses without use restrictions.
OPEN = {"apache-2.0", "mit", "bsd", "bsd-2-clause", "bsd-3-clause", "bsd-3-clause-clear", "gpl", "gpl-2.0", "gpl-3.0",
        "lgpl", "lgpl-2.1", "lgpl-3.0", "agpl-3.0", "mpl-2.0", "afl-3.0", "ms-pl", "eupl-1.2", "isc", "unlicense",
        "cc0-1.0", "pddl", "cc-by-4.0", "cc-by-3.0", "cc-by-sa-3.0", "cc-by-sa-4.0", "openmdw-1.0", "openmdw-1.1",
        "cdla-permissive-2.0", "odc-by", "wtfpl", "artistic-2.0", "bsl-1.0", "zlib"}

def lic_of(m):
    l = (m.get("cardData") or {}).get("license")
    if isinstance(l, list):
        l = l[0] if len(l) == 1 else ",".join(l)
    if not l:
        for t in m.get("tags") or []:
            if t.startswith("license:"):
                return t[8:]
    return l or ""

def base_of(m):
    b = (m.get("cardData") or {}).get("base_model")
    return (b[0] if b else "") if isinstance(b, list) else (b or "")

# ---------------------------------------------------------------- load and merge
# An id can appear in several files (publisher list, top downloads, top trending); only some copies carry `config`.
models = {}
for f in sorted(glob.glob(f"{DATA}/org-*.json")) + sorted(glob.glob(f"{DATA}/raw-*.json")):
    for m in json.load(open(f)):
        cur = models.setdefault(m["id"], {})
        for key, val in m.items():
            if val and not cur.get(key):
                cur[key] = val

children = {}
for mid, m in models.items():
    b = base_of(m)
    if b:
        children.setdefault(b, []).append(mid)

def own_mt(mid):
    return ((models.get(mid) or {}).get("config") or {}).get("model_type") or ""

def cfg_of(mid):
    """config of the repository, else of its base model (the survey keeps architectures, model_type, templates)."""
    c = (models.get(mid) or {}).get("config") or {}
    if c.get("model_type"):
        return c
    b = base_of(models.get(mid) or {})
    return ((models.get(b) or {}).get("config") or {}) if b else {}

def arch(mid):
    """model_type and where it comes from: config.json of the repository, of its base model, or of the repositories
    derived from it (quantized copies and fine-tunes, most frequent value)."""
    mt = own_mt(mid)
    if mt:
        return mt, ""
    b = base_of(models.get(mid) or {})
    if b and own_mt(b):
        return own_mt(b), "base model"
    c = Counter(own_mt(x) for x in children.get(mid, []) if own_mt(x))
    if c:
        return c.most_common(1)[0][0], "derived repos"
    return "", ""

# ---------------------------------------------------------------- sizes
card = {}
cp = os.path.join(ROOT, "data", "model-card-sizes.json")
if os.path.exists(cp):
    for c in json.load(open(cp, encoding="utf-8"))["models"]:
        card[c["repo"]] = c

def is_moe(m, mt, name):
    cf = m.get("config") or {}
    n, k = cf.get("num_experts"), cf.get("num_experts_per_tok")
    if isinstance(k, int) and k > 0 and (n is None or n > 1):
        return True
    if "moe" in mt and not (mt == "granitemoehybrid" and not k):
        return True
    return bool(re.search(r"moe", name, re.I) or re.search(r"\d[bm][-_]a\d+(?:\.\d+)?[bm](?![a-z])", name, re.I))

def own_active(mid, m, total_m, mt, mt_src):
    """(active millions or None, kind, source) from what the repository itself gives."""
    name = mid.split("/")[-1]
    if mid in card:
        c = card[mid]
        return round(c["b"] * 1000), c["kind"], c["src"]
    if re.search(r"gemma", name, re.I):
        e = re.search(r"(?:^|[-_])E(\d+(?:\.\d+)?)B(?![a-z])", name)
        if e:
            return round(float(e.group(1)) * 1000), "effective", "model name (E = effective, per-layer embeddings excluded)"
    if is_moe(m, mt, name):
        a = re.search(r"(?:^|[-_])A(\d+(?:\.\d+)?)([BM])(?![a-z])", name, re.I)
        if a:
            return round(float(a.group(1)) * (1000 if a.group(2).lower() == "b" else 1)), "active", "model name"
        two = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?)B-(\d+(?:\.\d+)?)B(?![a-z])", name, re.I)
        if two and float(two.group(1)) < float(two.group(2)):
            return round(float(two.group(1)) * 1000), "active", "model name"
        return None, "active", "unknown (mixture of experts, active size not published in the survey data)"
    if mt:
        where = "config.json" if not mt_src else f"config.json of {mt_src}"
        return total_m, "dense", f"{where}: no experts"
    return None, "", "unknown (no config.json in the survey data)"

# ---------------------------------------------------------------- rows
rows = []
for mid, m in models.items():
    pipe = m.get("pipeline_tag") or (m.get("cardData") or {}).get("pipeline_tag") or ""
    k = KIND.get(pipe)
    if MODE == "reranker" and pipe == "text-classification" and re.search(r"rerank|cross-encoder", mid, re.I):
        k = "reranker"
    if not k or CKPT.search(mid):
        continue
    total = (m.get("safetensors") or {}).get("total") or 0
    if not total:
        continue
    p = round(total / 1e6)
    mt, mt_src = arch(mid)
    act, ak, asrc = own_active(mid, m, p, mt, mt_src)
    tags = m.get("tags") or []
    lic = lic_of(m)
    r = {"id": mid, "a": mid.split("/")[0], "k": k, "p": p, "act": act, "ak": ak, "asrc": asrc,
         "mt": mt, "mts": mt_src, "dl": m.get("downloads") or 0, "lk": m.get("likes") or 0,
         "d": (m.get("createdAt") or "")[:10], "lic": lic, "base": base_of(m),
         "q": bool(QUANT.search(mid) or any(t.startswith("base_model:quantized:") for t in tags)),
         "pub": mid.split("/")[0] in PUB,
         "tools": any(t in ("function-calling", "tool-use", "tool_use", "tools", "tool-calling") for t in tags),
         "open": all(x.strip().lower() in OPEN for x in lic.split(",")) if lic else False,
         "ms": mid in MEASURED}
    c = cfg_of(mid)
    r["arch"] = c.get("architectures") or []
    r["colbert"] = "ColBERT" in tags
    r["flat"] = 'selectattr("role", "eq", "query")' in (c.get("chat_template_jinja") or "")
    rows.append(r)

# Active or effective size inherited from the base model when the repository gives none (quantized copies, fine-tunes).
by_id = {r["id"]: r for r in rows}
for r in rows:
    b = by_id.get(r["base"]) if r["base"] else None
    if b and b["asrc"].startswith("model card") and r["asrc"].startswith("model name"):
        r["act"], r["ak"], r["asrc"] = b["act"], b["ak"], f"base model {b['id']}: {b['asrc']}"
    elif r["ak"] in ("dense", "") or r["act"] is None:
        if b and b["ak"] in ("active", "effective") and b["act"] is not None and not b["asrc"].startswith("base model"):
            r["act"], r["ak"], r["asrc"] = b["act"], b["ak"], f"base model {b['id']}: {b['asrc']}"

# A value announced by the name or inherited can't exceed the stored total (a 78M draft named after its E2B target).
for r in rows:
    if r["act"] is not None and r["act"] > r["p"]:
        r["act"], r["asrc"] = None, "unknown (announced size above the stored total)"

for r in rows:
    r["v"] = variant(r["id"], r["base"], r["p"]) if MODE == "llm" else (
        "other" if re.search(r"test|random|dummy|debug|tiny-random", r["id"], re.I) else "model")
    r["h"], r["hn"] = herbert(r)
    r["hl"] = herbert_label(r["h"], r["hn"], r["ms"])

FOUR = re.compile(r"(?:^|[-_.])4(?:\.0)?B(?![a-z0-9])", re.I)  # a plain 4B, not A4B (active) nor E4B (effective)

def announced_4b(r):
    """The name says 4B, or the model card gives a base model whose name says 4B (a fine-tune of Qwen3-4B)."""
    if FOUR.search(r["id"].split("/")[-1]):
        return "name"
    if r["base"] and FOUR.search(r["base"].split("/")[-1]):
        return "base model"
    return ""

kept, out_n, margin, over = [], 0, [], []
for r in rows:
    r["mg"], r["over"] = "", ""
    if r["p"] <= LIMIT_B * 1000:
        kept.append(r)
    elif r["p"] <= MARGIN_B * 1000 and announced_4b(r):
        r["mg"] = "announced 4B (" + announced_4b(r) + "), kept up to 5.0B total"
        kept.append(r)
        margin.append(r)
    elif r["id"] in EXCEPTIONS:
        r["over"] = "above the 5.0B limit, kept as an exception: reference model of our benchmarks"
        kept.append(r)
        over.append(r)
    else:
        out_n += 1
rows = kept

# ---------------------------------------------------------------- output helpers
def fmt_m(p):
    if p is None:
        return "unknown"
    return f"{p / 1000:.2f}B" if p >= 1000 else f"{p}M"

def fmt_n(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else (f"{round(n / 1e3)}k" if n >= 1e3 else str(n))

def md_cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ") if s not in (None, "") else "-"

def default_view(r):
    return r["pub"] and not r["q"] and r["v"] != "other"

TITLE = {"llm": "Small chat models (0 to 4B)", "embedding": "Embedding models", "reranker": "Rerankers"}[MODE]
RULE = "total size of 4B or less (5.0B for the models announced as 4B)"
SUB = {"llm": "chat models, text and text + image, " + RULE,
       "embedding": "embedding models (search by meaning), " + RULE,
       "reranker": "rerankers (sorting the retrieved passages), " + RULE}[MODE]

def sort_key(r):
    a = r["act"] if r["act"] is not None else r["p"]
    return (a, r["p"], r["id"].lower())

def md_table(rs, with_role):
    head = ["Model"] + (["Role", "Variant"] if with_role else []) + ["Total", "Effective / active", "Source of the active size",
            "Architecture", "Herbert", "License", "Downloads (30 d)", "Created"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rs:
        kind = {"active": " (MoE)", "effective": " (effective)", "dense": " (dense)"}.get(r["ak"], "")
        act = fmt_m(r["act"]) + (kind if r["act"] is not None else "")
        mt = r["mt"] + (f" (from {r['mts']})" if r["mts"] else "") if r["mt"] else ""
        cells = [f"[{r['id']}](https://huggingface.co/{r['id']})"] + ([r["k"], r["v"]] if with_role else []) + [
            fmt_m(r["p"]) + (f" ({r['over']})" if r["over"] else (" (4B margin)" if r["mg"] else "")), act, r["asrc"], mt, r["hl"], r["lic"] + (" (open)" if r["open"] else ""), fmt_n(r["dl"]), r["d"]]
        out.append("| " + " | ".join(md_cell(c) for c in cells) + " |")
    return "\n".join(out)

with_role = MODE == "llm"
main = sorted([r for r in rows if default_view(r)], key=sort_key)
rest = sorted([r for r in rows if not default_view(r)], key=sort_key)
nunk = sum(r["act"] is None for r in rows)
nunk_main = sum(r["act"] is None for r in main)

intro = [f"# {TITLE}: catalog", "",
         f"Generated by `tools/gen.py` from the Hugging Face survey of {SURVEY} (`data/`). Columns, sources and rules: [README](README.md). "
         f"Sortable and filterable version: [`docs/index.html`](docs/index.html).", "",
         f"{len(rows)} models in all, {RULE}: rule in the [README](README.md#which-models). This page lists the {len(main)} models from the main publishers, without quantized copies"
         + (", base, instruct and reasoning variants only" if MODE == "llm" else ", test repositories left out")
         + f". The {len(rest)} others (fine-tunes and copies from other accounts, quantized versions"
         + (", specialised or intermediate variants" if MODE == "llm" else "") + ") are in [`catalog/`](catalog/) and in the HTML page.", ""] + (
         ["> [!NOTE]", "> " + EXCEPTION_NOTE, ""] if over else []) + [
         f"Sorted by effective or active size, then total size. Herbert column checked on {HERBERT_CHECKED} in the public Herbert code (herbert-jit-q4, branch `multi-modeles` at `86410a8`; README: [Herbert support](README.md#herbert-support)).", ""]
md = intro + [md_table(main, with_role), ""]
open(os.path.join(ROOT, "CATALOG.md"), "w", encoding="utf-8").write("\n".join(md))

# The long list, split so that each file stays readable on github.com.
os.makedirs(os.path.join(ROOT, "catalog"), exist_ok=True)
for f in glob.glob(os.path.join(ROOT, "catalog", "*.md")):
    os.remove(f)
# Split by total size, the size of the rule. The last band ends at 4B, or at 5B when it holds models of the 4B margin.
BANDS = ([(0, 1000, "under-1B"), (1000, 2000, "1B-to-2B"), (2000, 3000, "2B-to-3B"), (3000, 10**9, "3B-to-")] if MODE == "llm"
         else [(0, 500, "under-500M"), (500, 2000, "500M-to-2B"), (2000, 10**9, "2B-to-")])
index = [f"# {TITLE}: other repositories", "",
         "Fine-tunes and copies from other accounts, quantized versions" + (", specialised or intermediate variants" if MODE == "llm" else ", test repositories")
         + f", from the survey of {SURVEY}. Split by total size so that each page stays readable on github.com. "
         "The main table is [CATALOG.md](../CATALOG.md); the [HTML page](../docs/index.html) sorts and filters everything.", ""]
for lo_m, hi_m, slug in BANDS:
    part = [r for r in rest if lo_m <= r["p"] < hi_m]
    if not part:
        continue
    if slug.endswith("-to-"):
        slug += "4B" if max(r["p"] for r in part) <= LIMIT_B * 1000 else "5B"
    fn = f"{slug}.md"
    index.append(f"- [{slug.replace('-', ' ')}]({fn}): {len(part)} models"
                 + (" (above 4B, only the models announced as 4B, up to 5.0B)" if slug.endswith("-to-5B") else ""))
    open(os.path.join(ROOT, "catalog", fn), "w", encoding="utf-8").write(
        "\n".join([f"# {TITLE}: other repositories, {slug.replace('-', ' ')}", "",
                   f"Generated by `tools/gen.py`, survey of {SURVEY}. Columns: [README](../README.md).", "",
                   md_table(part, with_role), ""]))
open(os.path.join(ROOT, "catalog", "README.md"), "w", encoding="utf-8").write("\n".join(index) + "\n")

# ---------------------------------------------------------------- HTML
for r in rows:
    r["sz"] = r["act"] if r["act"] is not None else r["p"]
tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
SIZES = {"llm": [(500, "≤ 500M"), (1000, "≤ 1B"), (2000, "≤ 2B"), (3000, "≤ 3B")],
         "embedding": [(500, "≤ 500M"), (1000, "≤ 1B"), (2000, "≤ 2B"), (3000, "≤ 3B")],
         "reranker": [(500, "≤ 500M"), (1000, "≤ 1B"), (2000, "≤ 2B"), (3000, "≤ 3B")]}[MODE]
keep = ["id", "a", "k", "v", "p", "act", "ak", "asrc", "mt", "mts", "dl", "lk", "d", "lic", "base", "q", "pub", "tools", "open", "ms", "h", "hn", "hl", "sz", "mg", "over"]
page = (tpl.replace("__TITLE__", html.escape(TITLE)).replace("__SUB__", html.escape(SUB)).replace("__DATE__", SURVEY)
        .replace("__CHECKED__", HERBERT_CHECKED).replace("__N__", str(len(rows))).replace("__NPUB__", str(len(PUB)))
        .replace("__MODE__", MODE).replace("__RULE__", html.escape(RULE))
        .replace("__EXCEPTION__", (" " + html.escape(EXCEPTION_NOTE)) if over else "")
        .replace("__SIZES__", "".join(f'<option value="{v}">{html.escape(l)}</option>' for v, l in SIZES))
        .replace("__DATA__", json.dumps([{k: r[k] for k in keep} for r in rows], ensure_ascii=False, separators=(",", ":"))))
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8").write(page)

print(f"{MODE}: {len(rows)} rows, {len(main)} in CATALOG.md, {len(rest)} in catalog/, active unknown: {nunk} ({nunk_main} in the main table), "
      f"left out by the size rule: {out_n}")
for s_, n in Counter(re.sub(r"^base model \S+: ", "base model: ", r["asrc"]) for r in rows).most_common():
    print(f"  {n:5d}  {s_}")
print("  max total kept:", max(r["p"] for r in rows), "| above 4.0B without margin or exception:", [r["id"] for r in rows if r["p"] > 4000 and not (r["mg"] or r["over"])])
print("  4B margin, main table:", [(r["id"], r["p"]) for r in margin if r in main])
print("  4B margin, by base model only:", len([r for r in margin if r["mg"].startswith("announced 4B (base")]), "| margin in all:", len(margin))
print("  above 5.0B, kept as exceptions:", [(r["id"], r["p"], "measured" if r["ms"] else "named") for r in over])
print("  Herbert:", Counter(r["hl"] for r in rows).most_common(), "| main:", Counter(r["hl"] for r in main).most_common())
