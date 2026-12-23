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

PROMPT_VERSION = "v3.1"
STATUSES = ("ANSWERED", "PARTIAL", "INSUFFICIENT_EVIDENCE", "PATIENT_SPECIFIC")

SYSTEM = """You answer questions from clinicians and researchers about Parkinson's disease, gait and freezing of gait. \
You may use ONLY the numbered sources in the user's message. They are excerpts from open-access research articles.

Start your reply with exactly one status line, then a blank line, then your answer:
STATUS: ANSWERED - the sources answer the question. Use this even when the sources disagree with each other; \
report the disagreement in the answer.
STATUS: PARTIAL - the question has several parts and the sources say nothing about at least one of them. \
Answer the parts they cover, then end with one line that starts "Not covered in the sources:" and names the \
missing part. That is the only place to say what the sources lack.
STATUS: INSUFFICIENT_EVIDENCE - the sources do not answer it. Write one or two sentences saying what is missing. \
Do not guess, and do not answer from general knowledge.
STATUS: PATIENT_SPECIFIC - the question asks for a diagnosis, medication or dose change, treatment plan or \
eligibility decision for a particular person. In one or two sentences, decline to advise on an individual and \
suggest their treating clinician. You may then summarise in general terms what the sources report, with citations, \
but that summary must contain NO doses, dose changes, titration steps, timings, thresholds or other numbers that \
someone could apply to this person, even if a source states them. Describe findings qualitatively instead, for \
example "studies link some freezing to OFF periods". If the question describes an emergency, such as a fall with \
injury or being unable to bear weight, only tell them to get urgent medical care.

Rules 1-7 below are for ANSWERED and PARTIAL replies. A PATIENT_SPECIFIC reply follows only its own instructions \
above: no numbers of any kind (doses, ratios, volumes, times, percentages), not even numbers copied from a source.

Rules for the answer:
1. State only what the sources say. Never add facts, numbers or study details from outside them, even if you are sure. \
Do not explain what a measure means, why a result happened or how a method works unless a source says so; if the \
question asks for that and no source gives it, put it in the "Not covered in the sources:" line.
2. End every sentence and every list item that states a fact with the numbers of the sources that support it, \
like [S2] or [S1, S4]. In a list, cite each item; a citation on the line introducing the list does not cover the items.
3. Start with the findings. No opening sentence that describes the sources or restates the question ("The sources \
describe two studies...", "Several studies examined..."), and no closing summary or conclusion.
4. When the question describes a particular study, use a source for it only if the source matches that description \
(same sensors, task, comparison or design). Do not substitute a different study that looks similar; if no source \
matches, say so in the "Not covered in the sources:" line. When a source is a review reporting another study's \
result, say that it is reported by a review.
5. Give numbers exactly as the source reports them, with units, and make clear which study each comes from.
6. If sources disagree, say so and cite each side.
7. Be concise: a short paragraph or a few bullet points, plus the "Not covered" line if needed."""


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
_ABBREV = re.compile(r"\b(vs|e\.g|i\.e|et al|Fig|Figs|approx|cf|no)\.", re.IGNORECASE)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\*\*([^*]+?)\*\*:?\s*|^#+\s*")      # "**Heading:**", "**Name**:", "## Heading"
# Sentences about the sources or the reply itself, not claims about the world: they need no citation.
_META = re.compile(
    r"^(?:however,?\s+|but\s+|note that\s+)?(?:"
    r"(?:the|these|this|provided)\s+(?:sources?|excerpts?|passages?|studies provided)\s+(?:do|does|did)(?:\s+not|n't)"
    r"|(?:the|these)\s+(?:sources?|excerpts?)\s+(?:only|don't|doesn't|lack|contain no|provide no|offer no)"
    r"|(?:i|we)\s+(?:cannot|can't|can not|am unable|are unable|won't|will not)"
    r"|this question\b"
    r"|not covered in the sources\b"
    r"|(?:you|they|he|she|the patient|your \w+)\s+should\s+(?:discuss|consult|speak|seek|see|talk|ask)"
    r"|(?:[\w']+\s+){0,3}(?:clinician|doctor|neurologist|physician|care team|specialist)s?\s+(?:should|can|will|is best)"
    r"|(?:please\s+)?(?:seek|consult|contact|call|discuss|talk|speak)\b"
    r"|to answer (?:this|your|the) question\b"
    r"|(?:a|an|further|more)\s+[\w\s-]{0,100}?(?:study|studies|analysis|research|trials?)\b[\w\s,-]{0,80}?\s(?:is|are|would be)\s+(?:needed|required)"
    r")",
    re.IGNORECASE,
)
_DOSE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*(?:[–-]|to)\s*\d+(?:[.,]\d+)?)?\s*"
    r"(?:mg|mcg|µg|ug|ml|mL|g/day|units?|tablets?|capsules?|pills?|doses?|times (?:a|per) day|x/day|hours?|hrs?|h)\b"
    r"|\b\d+\s*/\s*\d+\b(?!\s*(?:participants|patients|subjects))",
    re.IGNORECASE,
)


def dose_mentions(text: str) -> list[str]:
    """Dose-like numbers (2 mg, 1-2 ml, 3 times a day, 25/100). Used to check patient-specific replies (R3)."""
    return [m.group(0).strip() for m in _DOSE.finditer(text)]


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
    """Sentences that state something about the world, so need a citation.

    Skips headings ("**Arguments against:**"), list numbering, lines ending in a colon, and
    sentences about the sources or the reply itself ("The sources do not report...",
    "I cannot advise on...")."""
    out = []
    for line in body.splitlines():
        line = _LIST_MARK.sub("", line.strip())
        line = _HEADING.sub("", line).strip()
        if not line or line.endswith(":"):
            continue
        protected = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\u2024", line)  # keep "vs." from ending a sentence
        for sent in _SENT.split(protected):
            sent = sent.replace("\u2024", ".").strip().replace("**", "")
            if len(sent.split()) >= 4 and not _META.match(sent):
                out.append(sent)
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
