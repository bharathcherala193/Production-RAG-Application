import argparse
import ast
import hashlib
import unicodedata
from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

import pandas as pd

CUAD_TXT_DIR = Path("data/cuad/full_contract_txt")   # raw contract
CUAD_CSV = Path("data/cuad/master_clauses.csv")       
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "cuad_contracts"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 100
MAX_CONTRACTS = None   
EMBED_BATCH_SIZE = 64  
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  
CATEGORY_COLUMNS = [
    "Governing Law", "Termination For Convenience", "Non-Compete", "Cap On Liability",
]


def contract_key(filename: str) -> str:
    stem = unicodedata.normalize("NFC", Path(filename).stem)
    return stem.replace("&", "_").replace("'", "_").rstrip(" -").casefold()


def load_labeled_clauses(csv_path: Path) -> dict[str, list[dict]]:
    df = pd.read_csv(csv_path, keep_default_na=False)
    clauses_by_contract = {}
    for _, row in df.iterrows():
        key = contract_key(row["Filename"])
        if key in clauses_by_contract:
            raise ValueError(f"Ambiguous CUAD filename: {row['Filename']}")
        clauses = []
        for category in CATEGORY_COLUMNS:
            raw = row[category].strip()
            if not raw:
                continue
            excerpts = ast.literal_eval(raw)
            if not isinstance(excerpts, list) or not all(isinstance(t, str) for t in excerpts):
                raise ValueError(f"Invalid clause list for {row['Filename']} / {category}")
            clauses.extend({"category": category, "text": t.strip()} for t in excerpts if t.strip())
        clauses_by_contract[key] = clauses
    return clauses_by_contract


def chunk_contract(contract_text: str, filename: str, labeled_clauses: list[dict]) -> list[Document]:
    docs: list[Document] = []
    remaining_text = contract_text

    for clause in labeled_clauses:
        clause_text = clause["text"]
        start = remaining_text.find(clause_text)
        if start == -1:
            # CUAD's answer text doesn't always match verbatim (whitespace/
            # OCR quirks) — skip clauses we can't locate rather than guess.
            continue

        docs.append(
            Document(
                page_content=clause_text,
                metadata={
                    "contract": filename,
                    "clause_category": clause["category"],
                    "start_char": start,
                    "end_char": start + len(clause_text),
                    "source_type": "labeled_clause",
                },
            )
        )
        # Blank out the matched span so the fallback splitter doesn't
        # re-chunk text we've already handled.
        remaining_text = remaining_text[:start] + " " * len(clause_text) + remaining_text[start + len(clause_text):]

    # Fallback splitter for everything not covered by a labeled clause.
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    for i, chunk in enumerate(splitter.split_text(remaining_text)):
        if chunk.strip():
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "contract": filename,
                        "clause_category": "unlabeled",
                        "chunk_index": i,
                        "source_type": "fallback_split",
                    },
                )
            )
    return docs
def make_doc_id(doc: Document) -> str:
    contract = doc.metadata.get("contract", "unknown")
    key = f"{contract}::{doc.page_content}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def build_index(*, check_only: bool = False) -> Chroma | None:
    labeled_clauses_by_contract = load_labeled_clauses(CUAD_CSV)

    txt_files = sorted(CUAD_TXT_DIR.glob("*.txt"))
    if not txt_files:
        raise ValueError(f"No contract texts in {CUAD_TXT_DIR}")
    keys = [contract_key(p.name) for p in txt_files]
    if len(keys) != len(set(keys)):
        raise ValueError("Ambiguous normalized filenames in text corpus")
    print(f"Matched {sum(k in labeled_clauses_by_contract for k in keys)}/{len(keys)} text files to CSV rows")
    if MAX_CONTRACTS is not None:
        txt_files = txt_files[:MAX_CONTRACTS]

    all_docs: list[Document] = []
    for txt_file in txt_files:
        contract_text = txt_file.read_text(encoding="utf-8", errors="ignore")
        labeled = labeled_clauses_by_contract.get(contract_key(txt_file.name), [])
        all_docs.extend(chunk_contract(contract_text, txt_file.name, labeled))

    all_docs = [d for d in all_docs if d.page_content.strip()]
    all_ids = [make_doc_id(d) for d in all_docs]
    seen_ids: set[str] = set()
    deduped_docs, deduped_ids = [], []
    for doc, doc_id in zip(all_docs, all_ids):
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        deduped_docs.append(doc)
        deduped_ids.append(doc_id)
    dropped = len(all_docs) - len(deduped_docs)
    all_docs, all_ids = deduped_docs, deduped_ids

    print(f"Built {len(all_docs)} unique chunks from {len(txt_files)} contracts ({dropped} exact duplicates dropped)")

    count = sum(doc.metadata["source_type"] == "labeled_clause" for doc in all_docs)
    print(f"Prepared {count} distinct labeled chunks")
    if check_only:
        return None

    print(f"Loading local embedding model ({EMBEDDING_MODEL})... (downloads once, then cached)")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,)
    existing = set(vectorstore.get(ids=all_ids)["ids"]) if all_ids else set()
    pending = [(doc, doc_id) for doc, doc_id in zip(all_docs, all_ids) if doc_id not in existing]
    print(f"{len(existing)} chunks already embedded from a previous run — {len(pending)} left to do")

    for i in range(0, len(pending), EMBED_BATCH_SIZE):
        chunk = pending[i:i + EMBED_BATCH_SIZE]
        batch_docs = [d for d, _ in chunk]
        batch_ids = [doc_id for _, doc_id in chunk]
        vectorstore.add_documents(batch_docs, ids=batch_ids)
        print(f"  embedded {len(existing) + i + len(chunk)}/{len(all_docs)} chunks")

    return vectorstore
def sanity_check(vectorstore: Chroma):
    queries = [
        "What is the governing law clause?",
        "Is there a non-compete restriction?",
    ]
    for q in queries:
        print(f"\nQuery: {q}")
        results = vectorstore.similarity_search(q, k=3)
        for r in results:
            print(f"  [{r.metadata.get('clause_category')}] {r.metadata.get('contract')} -> {r.page_content[:120]}...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Check chunking without writing a database")
    args = parser.parse_args()
    vectorstore = build_index(check_only=args.check_only)
    if vectorstore is not None:
        sanity_check(vectorstore)
