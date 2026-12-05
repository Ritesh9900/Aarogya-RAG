"""Section-aware token-based text chunking using LangChain and tiktoken."""

from __future__ import annotations

from functools import lru_cache

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str = "cl100k_base") -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return exact token count for a text string."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text))


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> list[Document]:
    """Split documents into token-bounded chunks, preferring paragraph/sentence boundaries."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", "? ", "! ", "; ", "\n", ", ", " ", ""],
    )
    return splitter.split_documents(documents)
