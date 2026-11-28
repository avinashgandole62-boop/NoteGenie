"""
PDF Ingest - PDF load, chunk, embed, store in ChromaDB
"""
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from config.settings import (
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR, UPLOAD_DIR
)

_embeddings_cache = None


def get_embeddings():
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings_cache


def load_pdf(pdf_path: str) -> list[Document]:
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def ingest_pdf(pdf_path: str, collection_name: str = "notes") -> int:
    print(f"[LOAD] {pdf_path}")
    docs = load_pdf(pdf_path)
    print(f"   Pages: {len(docs)}")

    filename = os.path.basename(pdf_path)
    for doc in docs:
        doc.metadata["source_file"] = filename

    chunks = split_documents(docs)
    print(f"   Chunks: {len(chunks)}")

    print("Creating embeddings...")
    embeddings = get_embeddings()

    print(f"Storing in ChromaDB (collection: {collection_name})...")
    # Purani collection delete kar
    try:
        temp = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        temp._client.delete_collection(collection_name)
        print("   Purani collection delete zali")
    except Exception:
        pass

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"[OK] {len(chunks)} chunks stored.")
    return len(chunks)


def get_vectorstore(collection_name: str = "notes") -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_PERSIST_DIR,
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        ingest_pdf(sys.argv[1])
    else:
        print("Usage: python core/ingest.py <pdf_path>")
