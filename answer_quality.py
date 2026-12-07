"""Validate structured answers and map excerpt citations to displayed documents."""
import re

IDK = "I don't know from the approved public corpus."


def finalize_answer(data, evidence, question=""):
    refused = {"decision": "refused_no_evidence", "answer": IDK, "sources": []}
    if not isinstance(data, dict) or data.get("answerable") is not True:
        return refused
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return refused
    answer = answer.strip()
    # Troubleshooting alone does not request shutdown/reset/restart instructions.
    disruptive = re.search(
        r"(?i)\b(?:config\s+bgp\s+shutdown|neighbor\s+\S+\s+shutdown|"
        r"shutdown\s+(?:all|neighbor)|clear\s+(?:ip\s+)?bgp|"
        r"systemctl\s+(?:restart|stop)|reboot|"
        r"(?:shut\s+down|shutdown|restart|reset|disable)\s+(?:all\s+)?(?:bgp|sessions?|neighbors?))\b",
        answer,
    )
    requested = re.search(r"(?i)\b(?:shutdown|shut\s+down|restart|reset|disable|reboot|clear)\b", question)
    if disruptive and not requested:
        return refused
    if answer.lower().startswith(("i don't know", "i don’t know")):
        return refused
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    if not cited or any(n < 1 or n > len(evidence) for n in cited):
        return refused
    # Keep one displayed source per document, and rewrite every excerpt reference.
    mapping, documents, sources = {}, {}, []
    for old in cited:
        hit = evidence[old - 1]
        key = (hit.get("url"), hit.get("file"), hit.get("source"))
        if key not in documents:
            number = len(sources) + 1
            documents[key] = number
            sources.append({"n": number, "product": hit["product"],
                            "file": hit["file"].replace(chr(92), "/").rsplit("/", 1)[-1],
                            "url": hit["url"], "score": hit["score"],
                            "cited_in_answer": True})
        mapping[old] = documents[key]
    answer = re.sub(r"\[(\d+)\]", lambda m: "[{}]".format(mapping[int(m[1])]), answer)
    # Different excerpt IDs may collapse to one document citation.
    def unique_citations(match):
        return "".join(dict.fromkeys(re.findall(r"\[\d+\]", match[0])))
    answer = re.sub(r"(?:\[\d+\][ \t]*){2,}",
                    lambda m: unique_citations(m) + (" " if m[0].endswith((" ", "\t")) else ""), answer)
    return {"decision": "answered", "answer": answer, "sources": sources}
