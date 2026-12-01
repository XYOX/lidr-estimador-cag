"""Context assembly: retrieved chunks wrapped in citable ``<source>`` blocks."""

from __future__ import annotations

from dataclasses import dataclass

from app.retrieval.pipeline import Candidate


@dataclass(frozen=True)
class ContextChunk:
    chunk_id: str
    document_id: str
    text: str

    @classmethod
    def from_candidate(cls, candidate: Candidate) -> ContextChunk:
        # The corpus ids travel in the chunk metadata; the DB primary key is internal.
        return cls(
            chunk_id=candidate.metadata["chunk_id"],
            document_id=candidate.metadata["budget_id"],
            text=candidate.content,
        )


    def as_source_block(self) -> str:
        """The chunk exactly as the generator sees it, carrying the ids it must cite."""
        return (
            f'<source chunk_id="{self.chunk_id}" document_id="{self.document_id}">\n'
            f"{self.text}\n</source>"
        )


def build_context_block(chunks: list[ContextChunk]) -> str:
    """One ``<source>`` per chunk, each carrying the ids the model must cite."""
    return "\n".join(c.as_source_block() for c in chunks)
