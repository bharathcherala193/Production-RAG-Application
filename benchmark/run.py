"""Run from the project root: python benchmark/run.py [--model llama3.1:8b]."""
import argparse
import gzip
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def load_data():
    with gzip.open(HERE / "corpus.json.gz", "rt", encoding="utf-8") as stream:
        corpus = json.load(stream)
    rows = [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 50 or len({r["id"] for r in rows}) != 50 or sum(r["answerable"] for r in rows) != 40:
        raise ValueError("Expected 50 unique cases including 40 answerable cases")
    if len(corpus) != 102 or len({r["contract"] for r in rows}) != 10:
        raise ValueError("Expected 102 searchable contracts and 10 question targets")
    if len({r["question"] for r in rows}) != len(rows):
        raise ValueError("Questions must be unique")
    for row in rows:
        source = corpus[row["contract"]]
        if bool(row["evidence"]) != row["answerable"]:
            raise ValueError(row["id"])
        for span in row["evidence"]:
            if not span["text"] or source[span["start"]:span["end"]] != span["text"]:
                raise ValueError(f"Invalid gold span: {row['id']}")
    return corpus, rows


def verify_source(source_path, corpus, rows):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    paragraphs = {d["title"]: d["paragraphs"][0] for d in source["data"]}
    if {title: p["context"] for title, p in paragraphs.items()} != corpus:
        raise ValueError("Search corpus differs from CUAD source")
    for row in rows:
        annotations = paragraphs[row["contract"]]["qas"]
        annotation = next(q for q in annotations if q["id"] == row["cuad_id"])
        if annotation["is_impossible"] == row["answerable"]:
            raise ValueError(f"Answerability differs from CUAD: {row['id']}")
        for span in row["evidence"]:
            if not any(a["answer_start"] <= span["start"] and
                       span["end"] <= a["answer_start"] + len(a["text"])
                       for a in annotation["answers"]):
                raise ValueError(f"Span outside CUAD annotation: {row['id']}")


def normalized(text):
    return " ".join(text.casefold().split())


def hit(row, docs):
    return any(doc.metadata["contract"] == row["contract"] and
               normalized(span["text"]) in normalized(doc.page_content)
               for doc in docs for span in row["evidence"])


def timed(search):
    start = time.perf_counter()
    result = search()
    return result, (time.perf_counter() - start) * 1000


def run(corpus, rows, model):
    from Ingest import chunk_contract, EMBEDDING_MODEL
    from generate import SYSTEM_PROMPT, format_context
    from rerank import rerank, RERANK_MODEL
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    from langchain_community.retrievers import BM25Retriever
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
    from sentence_transformers import CrossEncoder

    documents = [doc for title, text in corpus.items() for doc in chunk_contract(text, title, [])]
    print(f"Indexing {len(documents)} chunks from {len(corpus)} contracts", flush=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(collection_name="cuad_benchmark", embedding_function=embeddings)
    for start in range(0, len(documents), 256):
        vectorstore.add_documents(documents[start:start + 256])
    vector = vectorstore.as_retriever(search_kwargs={"k": 20})
    sparse = BM25Retriever.from_documents(documents)
    sparse.k = 20
    hybrid = EnsembleRetriever(retrievers=[sparse, vector], weights=[0.5, 0.5])
    encoder = CrossEncoder(RERANK_MODEL)
    llm = ChatOllama(model=model, temperature=0) if model else None
    # Warm model inference using a separate, unscored query.
    warm = hybrid.invoke("Which agreement describes the notice procedure?")
    rerank(encoder, "Which agreement describes the notice procedure?", warm, top_k=5)
    results = []
    for row in rows:
        query = row["question"]
        dense, dense_ms = timed(lambda: vector.invoke(query))
        combined, hybrid_ms = timed(lambda: hybrid.invoke(query))
        ranked, extra_ms = timed(lambda: rerank(encoder, query, combined, top_k=5))
        result = {"id": row["id"], "methods": {}}
        for name, docs, ms in [("vector", dense, dense_ms), ("hybrid", combined, hybrid_ms),
                               ("hybrid_reranked", ranked, hybrid_ms + extra_ms)]:
            result["methods"][name] = {
                "ms": round(ms, 2), "hit": hit(row, docs[:5]) if row["answerable"] else None,
                "top5": [{"contract": d.metadata["contract"], "text": d.page_content} for d in docs[:5]]}
        if llm:
            messages = [SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=f"Contract excerpts:\n\n{format_context(ranked)}\n\nQuestion: {query}")]
            answer = llm.invoke(messages).content
            result["answer"] = answer
            result["abstained"] = normalized(answer).strip(' ."') == normalized(
                "I couldn't find this in the retrieved contract excerpts")
        results.append(result)
        print(f"{row['id']} evaluated", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--source", type=Path, help="Optional official CUAD test.json to verify all labels")
    parser.add_argument("--model", help="Installed Ollama model for the reranked answers")
    parser.add_argument("--out", type=Path, default=Path("benchmark-results.json"))
    args = parser.parse_args()
    corpus, rows = load_data()
    if args.source:
        verify_source(args.source, corpus, rows)
    if args.validate:
        print(f"Validated {len(rows)} questions and all evidence offsets against {len(corpus)} source contracts.")
        return
    results = run(corpus, rows, args.model)
    summary = {}
    for method in results[0]["methods"]:
        values = [r["methods"][method] for r in results]
        eligible = [v for v in values if v["hit"] is not None]
        times = sorted(v["ms"] for v in values)
        summary[method] = dict(hits=sum(v["hit"] for v in eligible), answerable=len(eligible),
                               median_ms=statistics.median(times), p95_ms=times[math.ceil(.95*len(times))-1])
    if args.model:
        for label, flag in [("unanswerable", False), ("answerable", True)]:
            selected = [r for r,q in zip(results,rows) if q["answerable"] == flag]
            summary[label] = dict(abstained=sum(r["abstained"] for r in selected), total=len(selected))
    payload = dict(model=args.model, contracts=len(corpus), summary=summary, results=results)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
