from typing import List


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text by characters while attempting to end chunks at natural boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(cleaned):
        hard_end = min(start + chunk_size, len(cleaned))
        end = hard_end

        if hard_end < len(cleaned):
            candidates = [
                cleaned.rfind(". ", start, hard_end),
                cleaned.rfind("? ", start, hard_end),
                cleaned.rfind("! ", start, hard_end),
                cleaned.rfind("\n", start, hard_end),
            ]
            natural_end = max(candidates)
            if natural_end > start + chunk_size // 2:
                end = natural_end + 1

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)

    return chunks
