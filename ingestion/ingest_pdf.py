import argparse
from pathlib import Path

from config.setting import load_settings
from ingestion.chunking import chunk_pages
from ingestion.loaders.pdf_loader import load_pdf
from ingestion.stores.chroma_store import ChromaVectorStore
from llm.providers.ollama_embeddings import OllamaEmbedder


DOCS_DIR = Path(__file__).resolve().parent / "docs"

# find_pdfs 函數用於查找指定的 PDF 文件，如果未提供路徑，則默認查找 ingestion/docs 目錄下的所有 PDF 文件。
def find_pdfs(pdf_paths: list[Path] | None = None) -> list[Path]:
    if pdf_paths:
        resolved_paths = [path.expanduser().resolve() for path in pdf_paths]
        missing_paths = [path for path in resolved_paths if not path.is_file()]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(f"PDF file(s) not found: {missing}")
        return resolved_paths

    pdf_files = sorted(
        (path for path in DOCS_DIR.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    ) if DOCS_DIR.is_dir() else []
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {DOCS_DIR}")
    return pdf_files

# ingest_pdf 函數用於將單個 PDF 文件索引到本地 Chroma 向量存儲中。
# 首先加載設置，然後使用 load_pdf 函數提取 PDF 的頁面、文本和表格，
# 接著使用 chunk_pages 將頁面分割為文本和表格塊，
# 最後使用 OllamaEmbedder 生成嵌入並將其存儲到 Chroma 集合中。
def ingest_pdf(pdf_path: Path) -> int:
    pdf_path = pdf_path.expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    settings = load_settings()

    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages, source=pdf_path.name)
    if not chunks:
        raise ValueError(f"No text or tables were extracted from {pdf_path}")

    embedder = OllamaEmbedder(
        base_url=settings.ollama.base_url,
        model=settings.embedding.model,
    )
    embeddings = embedder.embed_documents([chunk["text"] for chunk in chunks])

    project_root = Path(__file__).resolve().parents[1]
    persist_directory = Path(settings.chroma.persist_directory)
    if not persist_directory.is_absolute():
        persist_directory = project_root / persist_directory

    store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=settings.chroma.collection,
    )
    store.replace_source(pdf_path.name, chunks, embeddings)

    print(f"Indexed {len(pages)} pages and {len(chunks)} chunks from {pdf_path.name}")
    print(f"Chroma collection: {settings.chroma.collection}")
    print(f"Persist directory: {persist_directory}")
    return len(chunks)

# ingest_pdfs 函數用於將多個 PDF 文件索引到本地 Chroma 向量存儲中。
def ingest_pdfs(pdf_paths: list[Path] | None = None) -> int:
    selected_pdfs = find_pdfs(pdf_paths)
    total_chunks = 0
    for pdf_path in selected_pdfs:
        total_chunks += ingest_pdf(pdf_path)
    print(f"Finished indexing {len(selected_pdfs)} PDF file(s), {total_chunks} chunks total")
    return total_chunks

# main 函數用於解析命令行參數，並調用 ingest_pdfs 函數進行 PDF 索引。
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index a PDF into the local Chroma store"
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        type=Path,
        help="Optional PDF paths; defaults to every PDF in ingestion/docs",
    )
    args = parser.parse_args()
    ingest_pdfs(args.pdfs or None)


if __name__ == "__main__":
    main()
