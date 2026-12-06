//! Retrieval bench for the document search of mAIstrow, without any chat model: `doc_index::update` then
//! `doc_index::search` (the code of the application) on a corpus where each question has its reference document, in three
//! modes (BM25 only, BM25 and vectors, and with the reranker), with the embedding model and the reranker served at that time.
//! Only difference with the application: the text of the documents comes from the corpus JSON instead of the file reader.
//!
//! rag-banc <control> <folder> <corpus.json> <questions.json> <label> <output.jsonl>
//! corpus.json: {"file.docx": {"title": …, "content": …}} ; questions.json: [{"q": …, "gold": "file.docx"}]
use pacman_harness::config::DocumentOpts;
use pacman_harness::doc_index::{self, FolderIndex};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const DEPTH: usize = 30;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (control, ws, corpus, queries, label, out) = (&a[1], Path::new(&a[2]), &a[3], &a[4], &a[5], &a[6]);
    let corpus: serde_json::Map<String, Value> = serde_json::from_str(&std::fs::read_to_string(corpus).unwrap()).unwrap();
    let queries: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(queries).unwrap()).unwrap();
    std::fs::create_dir_all(ws).unwrap();
    for (name, doc) in &corpus {
        let p = ws.join(name);
        if !p.exists() {
            std::fs::write(&p, doc.to_string()).unwrap();
        }
    }
    // Without a control service (Herbert servers started by hand, for example on the CPU of another machine):
    // RAG_EMBED_URL, RAG_EMBED_MODEL, RAG_QUERY_PREFIX, RAG_DOC_PREFIX, RAG_RERANK_URL, RAG_RERANK_MODEL replace the service status.
    // Otherwise <control> is the base URL of a local service that answers /v1/service/status (not public, see README).
    let status: Value = match std::env::var("RAG_EMBED_URL") {
        Ok(embed) => {
            let env = |k: &str| std::env::var(k).unwrap_or_default();
            json!({ "retrieval": {
                "embedding": { "path": embed, "model": env("RAG_EMBED_MODEL"), "query_prefix": env("RAG_QUERY_PREFIX"), "document_prefix": env("RAG_DOC_PREFIX") },
                "reranker": { "path": env("RAG_RERANK_URL"), "model": env("RAG_RERANK_MODEL") } } })
        }
        Err(_) => ureq::get(&format!("{control}/v1/service/status")).call().unwrap().into_json().unwrap(),
    };
    let r = &status["retrieval"];
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    let base = if std::env::var("RAG_EMBED_URL").is_ok() { "" } else { control.trim_end_matches('/') };
    let full: DocumentOpts = serde_json::from_value(json!({
        "embed_endpoint": format!("{base}{}", s(&r["embedding"]["path"])),
        "embed_model": s(&r["embedding"]["model"]),
        "embed_query_prefix": s(&r["embedding"]["query_prefix"]),
        "embed_document_prefix": s(&r["embedding"]["document_prefix"]),
        "rerank_endpoint": format!("{base}{}", s(&r["reranker"]["path"])),
        "rerank_model": s(&r["reranker"]["model"]),
    }))
    .unwrap();
    let embed_model = s(&r["embedding"]["model"]);
    let rerank_model = s(&r["reranker"]["model"]);
    eprintln!("{label} : embedding {embed_model}, reranker {rerank_model}, candidats {}", full.rerank_candidates);

    let mut index = FolderIndex::load(ws);
    let t0 = Instant::now();
    let mut extract = |path: &str| -> Result<Value, String> {
        let doc = corpus.get(path).ok_or("absent du corpus")?;
        let title = s(&doc["title"]);
        // `passages`: one passage per section (one article of law); otherwise `content`, one line per passage under the title.
        let passages: Vec<Value> = match doc["passages"].as_array() {
            Some(list) => list.iter().map(|p| json!({ "page": 1, "section": s(&p["section"]), "text": s(&p["text"]) })).collect(),
            None => s(&doc["content"])
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| json!({ "page": 1, "section": title, "text": l }))
                .collect(),
        };
        Ok(json!({ "unit": "page", "passages": passages }))
    };
    let update = index.update(ws, &full, None, &mut extract);
    let extracts: usize = index.docs.values().map(|d| d.extracts.len()).sum();
    eprintln!(
        "index : {} documents, {extracts} extraits, {} extraits, {} vectorisés en {:.1} s, notes {:?}",
        index.docs.len(),
        update.extracted.len(),
        update.embedded,
        t0.elapsed().as_secs_f32(),
        update.notes
    );

    let mut bm25 = full.clone();
    bm25.embed_endpoint.clear();
    bm25.rerank_endpoint.clear();
    let mut dense = full.clone();
    dense.rerank_endpoint.clear();
    let modes = [("bm25", &bm25), ("dense", &dense), ("rerank", &full)];
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
    let mut sums = vec![(0usize, 0usize, 0usize, 0f64, 0f64, 0usize); modes.len()];
    for q in &queries {
        let text = s(&q["q"]);
        // `gold`: one file, or a list of files or sections (article references), any one of which is enough.
        let gold: Vec<String> = match q["gold"].as_array() {
            Some(list) => list.iter().map(s).collect(),
            None => vec![s(&q["gold"])],
        };
        let is_gold = |h: &doc_index::Hit| gold.contains(&h.file) || h.section.as_ref().is_some_and(|x| gold.contains(x));
        for (m, (mode, opts)) in modes.iter().enumerate() {
            let t = Instant::now();
            let found = doc_index::search(ws, opts, &index, &text, None, DEPTH);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let rank = found.hits.iter().position(|h| is_gold(h)).map(|p| p + 1);
            let hits: Vec<Value> = found
                .hits
                .iter()
                .take(10)
                .map(|h| json!({ "file": h.file, "section": h.section, "gold": is_gold(h), "bm25": h.bm25_rank, "dense": h.dense_rank, "score": h.rerank_score }))
                .collect();
            let row = json!({ "label": label, "embedding": embed_model, "reranker": rerank_model, "mode": mode, "method": found.method,
                "q": text, "gold": gold, "rank": rank, "ms": ms, "notes": found.notes, "hits": hits });
            writeln!(f, "{row}").unwrap();
            let e = &mut sums[m];
            e.0 += (rank == Some(1)) as usize;
            e.1 += rank.is_some_and(|r| r <= 3) as usize;
            e.2 += rank.is_some_and(|r| r <= 6) as usize;
            e.3 += rank.map(|r| 1.0 / r as f64).unwrap_or(0.0);
            e.4 += ms;
            e.5 += 1;
        }
    }
    for ((mode, _), e) in modes.iter().zip(&sums) {
        let n = e.5 as f64;
        println!(
            "{label}\t{mode}\tR@1 {:.0} %\tR@3 {:.0} %\tR@6 {:.0} %\tMRR {:.3}\t{:.0} ms/question\t({} questions)",
            100.0 * e.0 as f64 / n,
            100.0 * e.1 as f64 / n,
            100.0 * e.2 as f64 / n,
            e.3 / n,
            e.4 / n,
            e.5
        );
    }
}
