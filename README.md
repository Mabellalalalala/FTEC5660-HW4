# FTEC5660 Homework 4

A retrieval-augmented generation (RAG) system for answering factual questions from a corpus of fictional company annual reports, earnings-call transcripts, and broker research reports. The implementation uses lexical retrieval and the assignment-provided DeepSeek generator; it does not use embeddings or an external data source.

## System architecture

```mermaid
flowchart TD
    A[HTML documents] --> B[BeautifulSoup parsing]
    B --> C[Table-to-text conversion]
    B --> D[Structure-aware chunking]
    C --> D
    D --> E[LangChain Documents + metadata]
    E --> F[Corpus-wide BM25 index]
    Q[Question] --> G[Query parsing]
    F --> H[Company and document-type filtering]
    G --> H
    H --> I[Metric / period-aware ranking]
    I --> J[Evidence validation and abstention]
    J -->|Evidence sufficient| K[Assignment-provided generator]
    J -->|Insufficient evidence| L[Empty retrieval / NOT FOUND]
```

## Implementation

- **HTML parsing and table-to-text:** BeautifulSoup and lxml parse each source document. `table_to_text()` converts table values into row-oriented text while retaining the caption, row labels, column headers, and printed values.
- **Chunking and metadata:** `chunk_document()` produces LangChain `Document` objects with a maximum length of 1,500 characters. Each chunk carries the required `source`, `company`, `fiscal_year`, and `doc_type` metadata; additional section metadata supports retrieval.
- **Query parsing:** `parse_query()` identifies the companies, requested fiscal year, and document type. It retains companies named in the question even when they are not present in the corpus, allowing the retriever to abstain for unsupported entities.
- **Indexing and retrieval:** `build_index()` builds a corpus-wide BM25 index using the production financial-aware tokenizer. `retrieve()` applies company/document filtering, metric and period evidence ranking, comparison-aware allocation, deduplication, and evidence validation. It returns at most five original chunks produced by `chunk_document()`.
- **Abstention and generation:** When the corpus does not contain evidence for the requested company, metric, or period, retrieval returns an empty list. Otherwise, the original evidence chunks are passed to the fixed assignment generator. The generator and its prompt are not customized.

## Homework 4 solution

The system follows the assignment pipeline: parse each HTML document, preserve table relationships through table-to-text conversion, split the document into metadata-bearing chunks, index the complete corpus with BM25, parse each question, and retrieve up to five evidence chunks. Company and document-type filtering reduce entity confusion; metric/period-aware ranking and comparison allocation help retrieve evidence for every requested company. A final evidence-validation step checks whether the requested fact is supported before returning chunks, enabling abstention for unsupported companies, years, and undisclosed metrics.

### Task 5 — Ablation study

The reproducible experiment script is [`experiments/ablation.py`](experiments/ablation.py). It evaluates retrieval deterministically on the public corpus and does not call the LLM. B0 follows the assignment baseline: BeautifulSoup `get_text()` without table-to-text conversion, `RecursiveCharacterTextSplitter` with 1,500-character chunks and zero overlap, required metadata, `rank-bm25` BM25 top-5 over the whole corpus, lowercase whitespace tokenization, no query parsing, and no abstention. V1–V4 then introduce the listed changes in sequence.

| Configuration | Recall@5 | Answerable retention | Unanswerable rejection |
|---|---:|---:|---:|
| B0 — Naive RAG baseline | 41.30% | 100.00% | 0.00% |
| V1 — Table-to-text | 39.13% | 100.00% | 0.00% |
| V2 — Structure-aware chunks | 19.57% | 100.00% | 0.00% |
| V3 — Metadata filtering | 19.57% | 100.00% | 0.00% |
| V4 — Financial tokenizer | 23.91% | 100.00% | 0.00% |
| Final optimized retriever | **100.00%** | **100.00%** | **100.00%** |

**Reproducibility.** These figures are from the latest successful local run of `python3 experiments/ablation.py` on the 60-question public test set. The script runs deterministically and does not call the Generator or any external API.

**Analysis.** B0 establishes the required flat-text lexical baseline and has 0% unanswerable rejection because it always returns top-5 chunks. V1 adds table-to-text conversion; V2 introduces structure-aware chunking; V3 adds metadata filtering; and V4 uses the financial tokenizer. The intermediate configurations retain evidence for all answerable questions but have relatively low Recall@5 and do not abstain on unanswerable questions. The final optimized retriever combines company/document filtering, metric- and period-aware evidence ranking, comparison-aware allocation, and evidence validation, achieving 100% on all three reported retrieval metrics. These are cumulative configurations, so the table should be interpreted as a comparison of the implemented pipeline stages, not as proof that each component independently improves recall.

**Limitations and error analysis.** The intermediate ablations use a simple whole-corpus BM25 ranker and therefore do not isolate every interaction in the production retriever. Comparison-aware allocation and evidence-aware reranking are coupled in the production `retrieve()` implementation and are not reported as unsupported standalone experiments. The latest full public end-to-end run answered 59 of 60 questions correctly (98.3%); the remaining error was q050, where the correct geographic revenue table was retrieved but the fixed generator selected the Americas FY2023 value (158.1) instead of the Europe, Middle East and Africa value (493.5). A row-level chunking prototype corrected that ambiguity but caused regressions on other questions, so it was not merged. The production code remains the Phase 7 version.

### Task 6 — Reflection

[Personal Reflection — To be completed by the student.]

## Installation and usage

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local `.env` file in the repository root containing your own key:

```text
DEEPSEEK_API_KEY=your_key_here
```

Run the public evaluation:

```bash
python3 hw4.py --data-folder public_test
```

Run the deterministic Task 5 ablation study (no LLM/API calls):

```bash
python3 experiments/ablation.py
```

Do not commit `.env`, API keys, virtual environments, generated indexes, or `results.csv`.

## Repository contents

- `hw4.py` — five assignment functions and the provided evaluation runner
- `requirements.txt` — runtime and experiment dependencies
- `experiments/ablation.py` — B0 and V1–V4 ablation implementations plus final retriever comparison
- `HW4_ABLATION_RESULTS.md` — supplementary Task 5 methodology and results
- `public_test/` — public corpus, questions, ground truth, table cells, and document probes
- `.gitignore` — excludes local secrets and generated files
