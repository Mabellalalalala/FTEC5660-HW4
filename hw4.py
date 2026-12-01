"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup
try:
    from rank_bm25 import BM25Okapi
except ImportError:
    class BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus
            self.df = {}
            for row in corpus:
                for token in set(row): self.df[token] = self.df.get(token, 0) + 1
            self.n = len(corpus)
        def get_scores(self, query):
            import math
            return [sum(row.count(t) * math.log((self.n + 1) / (self.df.get(t, 0) + 1)) for t in query) for row in self.corpus]

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

_COMPANY_REGISTRY: dict[str, str] = {}

def _company_key(name: str) -> str:
    return re.sub(r"\b(inc|corp|corporation|ltd|limited|plc|llc|co)\.?\b", "", re.sub(r"[^a-z0-9 ]", " ", name.lower())).strip()

def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("−", "-")
    return re.findall(r"\d[\d,.]*(?:%|[a-z])?|[a-z]+(?:-[a-z]+)*", text)

def _query_terms(question: str) -> list[str]:
    q = _tokens(question)
    expansions = {"cfo": ["cfo", "chief", "financial", "officer"], "employees": ["employees", "headcount"],
                  "headcount": ["headcount", "employees"], "cash": ["cash", "equivalents"],
                  "borrowings": ["borrowings", "borrowing"], "borrowing": ["borrowing", "borrowings"],
                  "receivable": ["receivable", "receivables"], "receivables": ["receivables", "receivable"]}
    out = list(q)
    for t in q:
        out.extend(expansions.get(t, []))
    return out

def _clean_text(node: Any) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _table_rows(table: Any) -> list[list[str]]:
    """Expand HTML row/col spans into a rectangular logical grid."""
    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}
    for r, tr in enumerate(table.find_all("tr")):
        row: list[str] = []
        col = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while (r, col) in occupied:
                row.append(occupied[(r, col)])
                col += 1
            value = _clean_text(cell)
            rs = max(1, int(cell.get("rowspan", 1) or 1))
            cs = max(1, int(cell.get("colspan", 1) or 1))
            for rr in range(r, r + rs):
                for cc in range(col, col + cs):
                    occupied[(rr, cc)] = value
            row.extend([value] * cs)
            col += cs
        while (r, col) in occupied:
            row.append(occupied[(r, col)])
            col += 1
        grid.append(row)
    width = max((len(r) for r in grid), default=0)
    return [r + [""] * (width - len(r)) for r in grid]


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table") or soup
    caption = table.find("caption", recursive=False)
    lines = [_clean_text(caption)] if caption and _clean_text(caption) else []
    rows = _table_rows(table)
    if not rows:
        return "\n".join(lines)
    # Header rows are those in thead. Fall back to the first row when it has
    # meaningful non-empty labels and the body has more than one row.
    thead = table.find("thead", recursive=False)
    header_rows = _table_rows(thead) if thead else []
    headers = header_rows[-1] if header_rows else (rows[0] if len(rows) > 1 else [])
    data_rows = rows[len(header_rows):] if header_rows else (rows[1:] if len(rows) > 1 else rows)
    for row in data_rows:
        if not any(row):
            continue
        # A colspan section row is represented by one repeated value.
        nonempty = [x for x in row if x]
        if nonempty and len(set(nonempty)) == 1 and len(nonempty) > 1:
            lines.append(nonempty[0][:MAX_LINE_CHARS])
            continue
        label = row[0] or "Row"
        parts = []
        for i, value in enumerate(row[1:], 1):
            if not value:
                continue
            col = headers[i] if i < len(headers) and headers[i] else f"Column {i + 1}"
            parts.append(f"{col}: {value}")
        if parts:
            # Keep each cell's row and column relationship. Wide rows are
            # emitted as continuation lines with the row label repeated.
            current = f"{label} | "
            for part in parts:
                addition = (" | " if current != f"{label} | " else "") + part
                if len(current) + len(addition) > MAX_LINE_CHARS:
                    lines.append(current.rstrip(" |"))
                    current = f"{label} | {part}"
                else:
                    current += addition
            lines.append(current.rstrip(" |"))
        else:
            lines.append(label[:MAX_LINE_CHARS])
    return "\n".join(lines)


def _document_metadata(file_name: str, soup: BeautifulSoup) -> tuple[str, int, str, str | None]:
    title = _clean_text(soup.find("h1")) if soup.find("h1") else ""
    subtitle = _clean_text(soup.find(class_="subtitle")) if soup.find(class_="subtitle") else ""
    first_headings = " ".join(_clean_text(h) for h in soup.find_all(["h1", "h2"], limit=2))
    broker_node = soup.find(class_="broker")
    broker = _clean_text(broker_node) if broker_node else None
    if broker_node and "|" in broker:
        broker = broker.split("|")[0].strip()
    doc_type = "annual_report"
    if re.search(r"earnings (?:conference )?call|transcript", f"{title} {subtitle} {first_headings}", re.I):
        doc_type = "earnings_call"
    elif broker_node or re.search(r"results review|equity research", f"{title} {subtitle} {first_headings}", re.I):
        doc_type = "research_report"
    year_match = re.search(r"(?:annual report|FY)(?:\s*|[-])?(20\d{2})", f"{title} {subtitle} {first_headings}", re.I)
    year = int(year_match.group(1)) if year_match else 2025
    if doc_type != "annual_report":
        year = 2025
    company = title
    company = re.sub(r"\s*\([^)]*\)\s*$", "", company).strip()
    company = re.sub(r"\s*\|.*$", "", company).strip()
    if not company:
        company = Path(file_name).stem
    _COMPANY_REGISTRY[_company_key(company)] = company
    return company, year, doc_type, broker


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "lxml")
    company, fiscal_year, doc_type, broker = _document_metadata(file_name, soup)
    root = soup.body or soup
    for tag in root.find_all(["script", "style", "nav", "footer"]):
        tag.decompose()
    units: list[str] = []
    heading = ""
    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if node.name.startswith("h"):
            heading = _clean_text(node)
            units.append(heading)
        elif node.name == "table":
            text = table_to_text(str(node))
            if text:
                units.append(text)
        else:
            text = _clean_text(node)
            if text:
                units.append(text)
    metadata = {"source": file_name, "company": company, "fiscal_year": fiscal_year, "doc_type": doc_type}
    if broker:
        metadata["broker"] = broker
    chunks: list[Document] = []
    current = ""
    def emit(text: str) -> None:
        nonlocal current
        if text.strip():
            chunks.append(Document(page_content=text.strip(), metadata=dict(metadata)))
        current = ""
    for unit in units:
        # Preserve table rows and headings, splitting only at whitespace for
        # unusually long narrative units.
        if "\n" in unit:
            pieces, part = [], ""
            for line in unit.splitlines():
                if len(line) > MAX_CHUNK_CHARS:
                    if part: pieces.append(part); part = ""
                    pieces.extend(line[i:i + MAX_CHUNK_CHARS] for i in range(0, len(line), MAX_CHUNK_CHARS))
                elif part and len(part) + 1 + len(line) > MAX_CHUNK_CHARS:
                    pieces.append(part); part = line
                else:
                    part = f"{part}\n{line}".strip()
            if part: pieces.append(part)
        else:
            pieces = [unit[i:i + MAX_CHUNK_CHARS] for i in range(0, len(unit), MAX_CHUNK_CHARS)] or [unit]
        for piece in pieces:
            candidate = f"{current}\n{piece}".strip() if current else piece
            if len(candidate) <= MAX_CHUNK_CHARS:
                current = candidate
            else:
                emit(current)
                current = piece
    emit(current)
    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    q = unicodedata.normalize("NFKC", question)
    companies: list[str] = []
    low = q.lower()
    for key, display in sorted(_COMPANY_REGISTRY.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", _company_key(q)):
            if display not in companies:
                companies.append(display)
    # Unknown subjects commonly occur before possessive metric phrases or in
    # the two alternatives after a comparison colon.
    if not companies:
        patterns = [r"(?:of|about|for|from)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,5})['’]s",
                    r"(?:between|than|: )\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,5})"]
        for pat in patterns:
            for m in re.finditer(pat, q):
                name = re.sub(r"\s+(?:at|in|on|held|had|was)$", "", m.group(1)).strip()
                if name and name.lower() not in {"which company", "what company"} and name not in companies:
                    companies.append(name)
    year_match = re.search(r"\b(?:FY|fiscal\s+year\s+|year\s+ended\s+)?(20\d{2})\b", q, re.I)
    fiscal_year = int(year_match.group(1)) if year_match else None
    if re.search(r"earnings\s+(?:conference\s+)?call|transcript|management\s+guide|repurchase programme", low):
        doc_type = "earnings_call"
    elif re.search(r"research report|results review|\brating\b|target price|\bbroker\b|\bforecast\b|\banalyst\b", low):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"
    return {"companies": companies, "fiscal_year": fiscal_year, "doc_type": doc_type}


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    docs = list(chunks or [])
    corpus = [_tokens(c.page_content) for c in docs]
    groups: dict[tuple[str, str], list[int]] = {}
    for i, c in enumerate(docs):
        m = c.metadata or {}
        groups.setdefault((_company_key(str(m.get("company", ""))), str(m.get("doc_type", ""))), []).append(i)
    return {"chunks": docs, "tokens": corpus, "bm25": BM25Okapi(corpus) if corpus else None, "groups": groups}


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not index or not index.get("chunks") or not index.get("bm25"):
        return []
    parsed = parse_query(question)
    wanted = parsed["companies"]
    if not wanted:
        return []
    available = {_company_key(str(c.metadata.get("company", ""))) for c in index["chunks"]}
    wanted_keys = [_company_key(c) for c in wanted]
    if any(k not in available for k in wanted_keys):
        return []
    terms = _query_terms(question)
    scores = index["bm25"].get_scores(terms)
    low = question.lower()
    metric_terms = [t for t in _tokens(question) if t not in {"what", "was", "were", "how", "much", "did", "the", "in", "at", "for", "which", "company", "more", "higher", "than", "and", "or", "of", "on", "its", "who", "is"}]
    metric_phrases = [p for p in ("net income", "gross profit", "operating income", "total assets", "cash and cash equivalents", "accounts receivable", "long-term borrowing", "employees", "total employees", "headcount", "number of people", "revenue by segment", "revenue by region") if p in low]
    segment_words = re.findall(r"\b(?:segment|region)\b", low)
    ranked: list[tuple[float, int]] = []
    for i, c in enumerate(index["chunks"]):
        m = c.metadata or {}; ck = _company_key(str(m.get("company", "")))
        if ck not in wanted_keys or (parsed["doc_type"] != m.get("doc_type")):
            continue
        text = c.page_content.lower()
        bonus = sum(2.5 for t in metric_terms if t in text)
        bonus += sum(8.0 for p in metric_phrases if p in text)
        if any(p in low for p in ("employees", "total employees", "headcount", "number of people")):
            if "total employees |" in text or "headcount |" in text:
                bonus += 35.0
            if "employees at 31 december" in text and "number of people" in text:
                bonus += 18.0
        row_hints = [p for p in metric_phrases if p not in ("revenue by segment", "revenue by region")]
        for hint in row_hints:
            if re.search(r"(?:^|\n)(?:[^\n|]*\b)?" + re.escape(hint) + r"[^\n]*\|", text):
                bonus += 12.0
        # Questions often name a segment or region explicitly. Matching the
        # named proper noun in a table row is stronger than a generic mention.
        for word in re.findall(r"\b[A-Z][A-Za-z]+\b", question):
            if word.lower() in text and "|" in text:
                bonus += 3.0
        if segment_words and ("segment" in text or "region" in text): bonus += 5.0
        if "|" in text: bonus += 2.0
        if parsed["fiscal_year"] and str(parsed["fiscal_year"]) in text: bonus += 1.5
        if "31 december" in low and "31 december" in text: bonus += 1
        ranked.append((float(scores[i]) + bonus, i))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    if len(wanted_keys) > 1:
        chosen = []
        for key in wanted_keys:
            company_items = [x for x in ranked if _company_key(str(index["chunks"][x[1]].metadata.get("company", ""))) == key]
            if company_items:
                # Reserve two high-quality, non-duplicate chunks per company
                # where available. This protects comparison evidence from
                # being crowded out by repeated narrative passages.
                local_seen = set()
                for item in company_items:
                    content_key = index["chunks"][item[1]].page_content
                    if content_key not in local_seen:
                        chosen.append(item); local_seen.add(content_key)
                    if len([x for x in chosen if _company_key(str(index["chunks"][x[1]].metadata.get("company", ""))) == key]) >= 2:
                        break
        if len(chosen) < len(wanted_keys): return []
        chosen += [x for x in ranked if x not in chosen]
        ranked = chosen
    if not ranked or ranked[0][0] <= 0:
        return []
    result = []
    seen = set()
    for _, i in ranked:
        c = index["chunks"][i]
        key = (c.metadata.get("source"), c.page_content)
        if key in seen:
            continue
        seen.add(key)
        result.append(c)
        if len(result) >= MAX_RETRIEVED:
            break
    # Validate answer-bearing evidence locally before returning candidates.
    # This is deliberately evidence-shaped rather than a global score cutoff:
    # the requested metric, period and (for numeric questions) a printed value
    # must occur in the same table row or factual sentence.
    qlow = question.lower()
    requested_year = parsed.get("fiscal_year")
    numeric_question = bool(re.search(r"\bhow much\b|\bwhat (?:was|were)\b|\bwhat .* in .*\b(?:usd|percent|%)", qlow))
    metric_phrases = [p for p in ("cash and cash equivalents", "net accounts receivable", "accounts receivable", "long-term borrowing", "total assets", "total equity", "net income", "gross profit", "operating income", "largest single customer", "revenue", "total employees", "employees", "headcount", "number of people", "customer churn rate", "lobbying expenses", "carbon offset purchases", "target price", "investment rating", "rating", "share repurchase programme", "revenue growth", "chief financial officer", "chief executive officer", "audit firm", "audited", "headquartered", "headquarters") if p in qlow]
    # Prefer the most specific phrase when a general word such as revenue is
    # also present in a compound request.
    metric_phrases.sort(key=len, reverse=True)
    primary_metric = metric_phrases[0] if metric_phrases else ""
    def supports(company_key: str) -> bool:
        company_chunks = [c for c in result if _company_key(str(c.metadata.get("company", ""))) == company_key]
        for c in company_chunks:
            lines = [x.strip().lower() for x in c.page_content.splitlines() if x.strip()]
            for pos, line in enumerate(lines):
                window = " ".join(lines[max(0, pos-3):min(len(lines), pos+4)])
                if primary_metric == "net accounts receivable":
                    metric_ok = "accounts receivable, net" in window or primary_metric in window
                elif primary_metric == "investment rating":
                    metric_ok = "rating" in window or primary_metric in window
                elif primary_metric == "headquartered":
                    metric_ok = "headquarters" in window or primary_metric in window
                elif primary_metric == "audit firm":
                    metric_ok = "audited" in window or primary_metric in window
                else:
                    metric_ok = primary_metric in window
                if not metric_ok and primary_metric in ("revenue", "employees"):
                    metric_ok = re.search(rf"\b{primary_metric}\b", window) is not None
                if not metric_ok:
                    continue
                year_ok = requested_year is None or re.search(rf"\b(?:fy)?{requested_year}\b|\b31 december {requested_year}\b", window) is not None
                # Narrative statements in a document inherit its reporting
                # year. Table evidence must still show the requested year in
                # its local row/header to preserve historical-column safety.
                if not year_ok and "|" not in window and c.metadata.get("fiscal_year") == requested_year:
                    year_ok = True
                if not year_ok:
                    continue
                if numeric_question and not re.search(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", window):
                    continue
                return True
        return False
    if any(not supports(_company_key(c)) for c in wanted):
        return []
    return result


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
