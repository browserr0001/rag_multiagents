"""
Simple recursive character-based chunking strategy, in the spirit of
LangChain's RecursiveCharacterTextSplitter: split on paragraph breaks first,
fall back to sentence breaks, then hard character windows, so chunks stay
under a target size without cutting mid-sentence when avoidable. Adjacent
chunks overlap so retrieval doesn't lose context at a chunk boundary.
"""

import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int


def _split_on(text: str, separator: str) -> List[str]:
    parts = [p for p in text.split(separator) if p.strip()]
    return parts


def recursive_split(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
    separators = ["\n\n", "\n", ". "]
    pieces = [text]
    for sep in separators:
        next_pieces = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                next_pieces.append(piece)
            else:
                next_pieces.extend(_split_on(piece, sep))
        pieces = next_pieces

    # Merge small pieces back together up to chunk_size, with overlap
    chunks: List[str] = []
    current = ""
    for piece in pieces:
        candidate = (current + " " + piece).strip() if current else piece.strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                # start next chunk with overlap from the tail of the previous one
                overlap_text = current[-chunk_overlap:] if chunk_overlap < len(current) else current
                current = (overlap_text + " " + piece.strip()).strip()
            else:
                # single piece longer than chunk_size, hard-split it
                for i in range(0, len(piece), chunk_size - chunk_overlap):
                    chunks.append(piece[i:i + chunk_size].strip())
                current = ""
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


def chunk_document(text: str, source: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[Chunk]:
    raw_chunks = recursive_split(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [Chunk(text=c, source=source, chunk_index=i) for i, c in enumerate(raw_chunks)]
