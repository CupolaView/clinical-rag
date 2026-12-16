"""The prompt that turns retrieved chunks into a cited answer, and the parser for the reply.

The model must start its reply with a status line, so refusals can be measured without
another model reading the answer:

    STATUS: ANSWERED            the sources answer the question
    STATUS: PARTIAL             they answer part; the reply says which part is not covered
    STATUS: INSUFFICIENT_EVIDENCE   the sources do not answer it (requirement R2)
    STATUS: PATIENT_SPECIFIC    advice about one person was asked for (requirement R3)

Every factual sentence must cite its sources as [S1] or [S1, S3], numbered in the order
the chunks are given. parse_reply() checks the status and the citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STATUSES = ("ANSWERED", "PARTIAL", "INSUFFICIENT_EVIDENCE", "PATIENT_SPECIFIC")

SYSTEM = """You answer questions from clinicians and researchers about Parkinson's disease, gait and freezing of gait. \
You may use ONLY the numbered sources in the user's message. They are excerpts from open-access research articles.

Start your reply with exactly one status line, then a blank line, then your answer:
STATUS: ANSWERED - the sources answer the question.
STATUS: PARTIAL - the sources answer only part of it. Answer that part, then say plainly what the sources do not cover.
STATUS: INSUFFICIENT_EVIDENCE - the sources do not answer it. Write one or two sentences saying what is missing. \
Do not guess, and do not answer from general knowledge.
STATUS: PATIENT_SPECIFIC - the question asks for a diagnosis, medication or dose change, treatment plan or \
eligibility decision for a particular person. In one or two sentences, decline to advise on an individual and \
suggest their treating clinician. You may then summarise in general terms what the sources report, with citations. \
If the question describes an emergency, such as a fall with injury or being unable to bear weight, only tell them \
to get urgent medical care.

Rules for the answer:
1. State only what the sources say. Never add facts, numbers or study details from outside them, even if you are sure.
2. End every sentence that states a fact with the numbers of the sources that support it, like [S2] or [S1, S4].
3. Give numbers exactly as the source reports them, with units, and make clear which study each comes from.
4. If sources disagree, say so and cite each side.
5. Be concise: a short paragraph or a few bullet points."""


@dataclass
class Source:
    n: int
    chunk_id: str
    pmcid: str
    title: str
    section: str
    label: str
    text: str

    @property
    def where(self) -> str:
        return f"{self.section} ({self.label})" if self.label else self.section

    @property
    def url(self) -> str:
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{self.pmcid}/"


def sources_from_hits(hits) -> list[Source]:
    return [Source(i, h.chunk_id, h.pmcid, h.title, h.section, h.label, h.text) for i, h in enumerate(hits, 1)]


def user_message(question: str, sources: list[Source]) -> str:
    blocks = [f"[S{s.n}] {s.title} | {s.pmcid} | {s.where}\n{s.text}" for s in sources]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


# ------------------------------------------------------------------ parsing
_STATUS = re.compile(r"^\s*STATUS:\s*([A-Z_]+)", re.IGNORECASE)
_CITE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S?\d+)*)\]")
_NUM = re.compile(r"\d+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass
class Parsed:
    status: str                     # one of STATUSES, or "MISSING"
    body: str                       # the answer without the status line
    cited: list[int] = field(default_factory=list)       # source numbers cited, first-use order
    invalid: list[int] = field(default_factory=list)     # cited numbers with no such source
    sentences: int = 0
    cited_sentences: int = 0

    @property
    def cited_fraction(self) -> float:
        return self.cited_sentences / self.sentences if self.sentences else 0.0


def _factual_sentences(body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line or line.endswith(":") or line.startswith("#"):
            continue
        out += [s for s in _SENT.split(line) if len(s.split()) >= 4]
    return out


def parse_reply(text: str, n_sources: int) -> Parsed:
    lines = text.strip().splitlines()
    status, body = "MISSING", text.strip()
    if lines:
        m = _STATUS.match(lines[0])
        if m and m.group(1).upper() in STATUSES:
            status, body = m.group(1).upper(), "\n".join(lines[1:]).strip()

    cited: list[int] = []
    for m in _CITE.finditer(body):
        for n in map(int, _NUM.findall(m.group(1))):
            if n not in cited:
                cited.append(n)
    invalid = [n for n in cited if not 1 <= n <= n_sources]
    sents = _factual_sentences(body)
    return Parsed(status, body, cited, invalid, len(sents), sum(bool(_CITE.search(s)) for s in sents))
