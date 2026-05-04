"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, and structure-aware chunking.
Compare with basic chunking (baseline).

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load all markdown/text files from data/."""
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})
    return docs


# ─── Baseline: Basic Chunking ────────────────────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split by paragraph (\\n\\n).
    Baseline for comparison — already implemented.
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — group sentences with similar topics.

    Args:
        text: Input text.
        threshold: Cosine similarity threshold. Below threshold -> new chunk.
        metadata: Metadata for each chunk.

    Returns:
        List of Chunk objects grouped by semantic similarity.
    """
    metadata = metadata or {}

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n\n', text) if s.strip()]
    if not sentences:
        return []

    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)

    def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    chunks: list[Chunk] = []
    current_group = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = cosine_sim(embeddings[i - 1], embeddings[i])
        if sim < threshold:
            chunks.append(Chunk(
                text=" ".join(current_group),
                metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"},
            ))
            current_group = []
        current_group.append(sentences[i])

    if current_group:
        chunks.append(Chunk(
            text=" ".join(current_group),
            metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"},
        ))
    return chunks


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) -> return parent (context).

    Args:
        text: Input text.
        parent_size: Chars per parent chunk.
        child_size: Chars per child chunk.
        metadata: Metadata for each chunk.

    Returns:
        (parents, children) — each child has parent_id linking to a parent.
    """
    metadata = metadata or {}

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    parents: list[Chunk] = []
    children: list[Chunk] = []

    current_text = ""
    for para in paragraphs:
        if len(current_text) + len(para) > parent_size and current_text:
            pid = f"parent_{len(parents)}"
            parents.append(Chunk(
                text=current_text.strip(),
                metadata={**metadata, "chunk_type": "parent", "parent_id": pid},
            ))
            current_text = ""
        current_text += para + "\n\n"

    if current_text.strip():
        pid = f"parent_{len(parents)}"
        parents.append(Chunk(
            text=current_text.strip(),
            metadata={**metadata, "chunk_type": "parent", "parent_id": pid},
        ))

    for parent in parents:
        pid = parent.metadata["parent_id"]
        parent_text = parent.text
        start = 0
        while start < len(parent_text):
            end = min(start + child_size, len(parent_text))
            boundary = parent_text.rfind(" ", start, end)
            if boundary <= start or end == len(parent_text):
                boundary = end
            child_text = parent_text[start:boundary].strip()
            if child_text:
                children.append(Chunk(
                    text=child_text,
                    metadata={**metadata, "chunk_type": "child", "chunk_index": len(children)},
                    parent_id=pid,
                ))
            start = boundary

    return parents, children


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers -> chunk by logical structure.
    Preserves tables, code blocks, lists within each section.

    Args:
        text: Markdown text.
        metadata: Metadata for each chunk.

    Returns:
        List of Chunk objects, each = 1 section (header + content).
    """
    metadata = metadata or {}

    sections = re.split(r'(^#{1,3}\s+.+$)', text, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    current_header = ""
    current_content = ""

    for part in sections:
        if re.match(r'^#{1,3}\s+', part):
            if current_content.strip():
                chunks.append(Chunk(
                    text=f"{current_header}\n{current_content}".strip(),
                    metadata={**metadata, "section": current_header.strip(), "strategy": "structure",
                              "chunk_index": len(chunks)},
                ))
            current_header = part.strip()
            current_content = ""
        else:
            current_content += part

    if current_content.strip():
        chunks.append(Chunk(
            text=f"{current_header}\n{current_content}".strip(),
            metadata={**metadata, "section": current_header.strip(), "strategy": "structure",
                      "chunk_index": len(chunks)},
        ))

    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.

    Returns:
        {"basic": {...}, "semantic": {...}, "hierarchical": {...}, "structure": {...}}
    """
    results: dict[str, dict] = {}

    all_basic: list[Chunk] = []
    all_semantic: list[Chunk] = []
    all_hier_parents: list[Chunk] = []
    all_hier_children: list[Chunk] = []
    all_structure: list[Chunk] = []

    for doc in documents:
        all_basic.extend(chunk_basic(doc["text"], metadata=doc["metadata"]))
        all_semantic.extend(chunk_semantic(doc["text"], metadata=doc["metadata"]))
        parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        all_hier_parents.extend(parents)
        all_hier_children.extend(children)
        all_structure.extend(chunk_structure_aware(doc["text"], metadata=doc["metadata"]))

    def stats(chunks: list[Chunk]) -> dict:
        if not chunks:
            return {"num_chunks": 0, "avg_length": 0, "min_length": 0, "max_length": 0}
        lengths = [len(c.text) for c in chunks]
        return {
            "num_chunks": len(chunks),
            "avg_length": round(sum(lengths) / len(lengths)),
            "min_length": min(lengths),
            "max_length": max(lengths),
        }

    results["basic"] = stats(all_basic)
    results["semantic"] = stats(all_semantic)
    results["hierarchical"] = {
        "parents": stats(all_hier_parents),
        "children": stats(all_hier_children),
        **stats(all_hier_children),
    }
    results["structure"] = stats(all_structure)

    print(f"\n{'Strategy':<20} {'Chunks':>8} {'Avg Len':>10} {'Min':>6} {'Max':>6}")
    print("-" * 54)
    for name in ["basic", "semantic", "structure"]:
        s = results[name]
        print(f"{name:<20} {s['num_chunks']:>8} {s['avg_length']:>10} {s['min_length']:>6} {s['max_length']:>6}")
    hp = results["hierarchical"]["parents"]
    hc = results["hierarchical"]["children"]
    print(f"{'hierarchical (P/C)':<20} {hp['num_chunks']}/{hc['num_chunks']:>5} "
          f"{hc['avg_length']:>10} {hc['min_length']:>6} {hc['max_length']:>6}")

    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, s in results.items():
        print(f"  {name}: {s}")
