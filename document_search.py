"""Document scope and ranking for explicit SONiC User Manual requests."""
import re


def document_scope(question):
    if not re.search(r"(?i)\bsonic(?:[\s_-]+)user(?:[\s_-]+)manual(?:\.md)?\b", question or ""):
        return None
    return {
        "file": "SONiC-User-Manual.md",
        "source_ids": ["sonic-operations"],
        "paths": [r"doc\user-manual\SONiC-User-Manual.md",
                  "doc/user-manual/SONiC-User-Manual.md", "SONiC-User-Manual.md"],
    }


def document_filter(models, scope):
    # This is added to the existing must conditions, never substituted for them.
    return models.Filter(should=[
        models.FieldCondition(key=key, match=models.MatchAny(any=scope["paths"]))
        for key in ("relative_path", "metadata.relative_path", "metadata.file")
    ])


def is_contents_chunk(text):
    text = (text or "").replace("\u200b", "")
    links = re.findall(r"(?m)^\s*[-*]\s+\[[^\]]+\]\(#[^)]+\)", text)
    lines = [line for line in text.splitlines() if line.strip()]
    return len(links) >= 3 and (
        "table of contents" in text.lower() or len(links) >= max(1, len(lines)) * .4
    )


def rank_document_hits(hits, question, k):
    sections = re.findall(r"(?i)\bsection\s+(\d+(?:\.\d+)+)\b", question or "")
    section = sections[-1] if sections else None
    heading = re.compile(r"(?mi)^\s*#{1,6}\s*" + re.escape(section) + r"(?:\s|$)") if section else None
    terms = set(re.findall(r"[a-z][a-z0-9_-]{2,}", (question or "").lower()))
    terms -= {"according", "section", "sonic", "user", "manual", "which", "what", "the", "and", "from", "with"}

    def rank(hit):
        text = hit["text"].replace("\u200b", "")
        words = set(re.findall(r"[a-z][a-z0-9_-]{2,}", text.lower()))
        return (bool(heading and heading.search(text)), len(terms & words), hit["score"])

    # Scores remain the original cosine scores; no threshold is artificially raised.
    return sorted((hit for hit in hits if not is_contents_chunk(hit["text"])), key=rank, reverse=True)[:k]
