# Task 5 Ablation Study

## Method

The production `hw4.py` is kept separate from the experiment harness. `experiments/ablation.py` evaluates the public corpus deterministically with the assignment's `retrieval_hit()` scorer and does not call the Generator or any external API.

**B0 — Naive RAG baseline** follows the assignment specification:
- BeautifulSoup `get_text()`; no table-to-text conversion.
- `RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=0)`.
- Required metadata: `source`, `company`, `fiscal_year`, and `doc_type`.
- `rank-bm25` `BM25Okapi`, top-5 over the whole corpus.
- Lowercase whitespace tokenization (`text.lower().split()`).
- No query parsing or metadata filtering.
- Never returns an empty list.

V1 introduces table-to-text conversion. V2 changes the text segmentation to structure-aware chunks. V3 adds query parsing and metadata filtering. V4 changes the tokenizer to the production financial-aware tokenizer. The final optimized row evaluates the production `build_index()` and `retrieve()` functions.

## Actual public-test results

| Configuration | Recall@5 | Answerable retention | Unanswerable rejection |
|---|---:|---:|---:|
| B0 — Naive RAG baseline | 41.30% | 100.00% | 0.00% |
| V1 — Table-to-text | 39.13% | 100.00% | 0.00% |
| V2 — Structure-aware chunks | 19.57% | 100.00% | 0.00% |
| V3 — Metadata filtering | 19.57% | 100.00% | 0.00% |
| V4 — Financial tokenizer | 23.91% | 100.00% | 0.00% |
| Final optimized retriever | **100.00%** | **100.00%** | **100.00%** |

**Reproducibility:** These figures are from the latest successful local run of `python3 experiments/ablation.py` on the 60-question public test set. The script runs deterministically and does not call the Generator or any external API.

The final optimized retrieval figures reflect the Phase 7 deterministic evaluation: all answerable questions retain evidence and all unanswerable questions are rejected. The end-to-end Generator result is separate: the latest full public run returned 59/60 correct answers (98.3%).

## Component findings

- **B0:** Establishes the required flat-text lexical baseline. It always returns top-5 chunks, so its unanswerable rejection rate is 0% by design. Recall@5 is 41.30%.
- **V1:** Adds table-to-text conversion while retaining the experiment's simple lexical retrieval setup. Recall@5 is 39.13%.
- **V2:** Introduces structure-aware chunking. Recall@5 is 19.57% in this intermediate configuration.
- **V3:** Adds metadata filtering. Recall@5 remains 19.57%; answerable retention remains 100%, while unanswerable rejection remains 0% in this variant.
- **V4:** Uses the financial tokenizer. Recall@5 is 23.91%; the intermediate variants still do not apply the final evidence-based abstention logic.
- **Final optimized retriever:** Uses the production `build_index()` and `retrieve()` functions, combining company/document filtering, metric- and period-aware ranking, comparison-aware allocation, and evidence-based abstention. It achieves 100% Recall@5, answerable retention, and unanswerable rejection.

The intermediate configurations are cumulative pipeline variants evaluated with the experiment harness. Their results should not be interpreted as isolated causal effects of each individual component. Comparison-aware allocation and evidence-aware reranking share candidate scores, deduplication, and company-slot allocation in the production `retrieve()` function, so they are not assigned fabricated standalone results.

## Error analysis

The latest full end-to-end public run achieved 59/60 correct answers (98.3%). The remaining error was q050: the correct Brightwater Software FY2024 report and geographic revenue table were retrieved, but the fixed Generator selected Americas FY2023 revenue (158.1) instead of Europe, Middle East and Africa FY2023 revenue (493.5). A row-level chunking prototype supplied narrower evidence for q050 but reduced recall on other questions, so it was not merged. The submitted production implementation remains the Phase 7 version.

## Reproducibility and limitations

From the repository root, install dependencies with `pip install -r requirements.txt`, then run:

```bash
python3 experiments/ablation.py
```

The script uses `rank-bm25` and `RecursiveCharacterTextSplitter` as declared dependencies. It performs no Generator calls, so Task 4 answer accuracy and API cost are not measured by this experiment. The public set is a development set; the private grading corpus may produce different results.
