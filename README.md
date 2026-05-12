# Column Mapping Pipeline

This repository demonstrates a staged semantic alignment pipeline that maps extracted spreadsheet headers to a curated taxonomy of document fields using a hybrid retrieval and re-ranking architecture.

## Overview

The pipeline implements a multi-phase, transformer-driven workflow composed of:

1. Model initialization and corpus vectorization
2. Semantic candidate generation via a bi-encoder stage
3. Fine-grained pairwise re-ranking using a cross-encoder
4. Spreadsheet ingestion and output presentation

The canonical implementation resides in `crossencoder (1).py`.

## Pipeline Architecture

### 1. Model initialization and corpus vectorization

`integrate_file_and_models()` bootstraps the pipeline by:

- loading a bi-encoder (`intfloat/e5-small-v2`) for dense semantic retrieval
- loading a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for discriminative pairwise scoring
- compiling a fixed ontology of target document fields in `docs`
- transforming each field label into a normalized passage token sequence, e.g. `passage: Vendor Name`
- computing an offline dense embedding matrix `encoded_data` for the entire field inventory

This stage establishes a static semantic index used throughout the retrieval and ranking phases.

### 2. Semantic candidate generation

`process_extracted_headers(headers, bi_model, cross_model, docs, encoded_data, k=3)` executes the primary retrieval workflow.

For each input header, the pipeline:

- normalizes the header into a query statement
- obtains a dense query vector from the bi-encoder
- computes cosine similarity against the precomputed document embedding matrix
- performs top-`k` candidate selection to reduce the search space

This stage is optimized for throughput by decoupling query encoding from the static embedding corpus, enabling rapid semantic nearest-neighbor retrieval.

### 3. Pairwise cross-encoder re-ranking

After candidate generation, the same function transitions into a precision-focused re-ranking step:

- constructs pairwise input tuples of the form `[query_text, doc_label]`
- feeds candidate pairs to the cross-encoder for calibrated relevance scoring
- identifies the highest-scoring field label as the best alignment
- produces a structured tuple `(input_header, best_match, best_score)` for each header

The dual-stage architecture leverages the efficiency of the bi-encoder for broad recall and the discriminative acuity of the cross-encoder for exact-match refinement.

### 4. Spreadsheet ingestion and field extraction

The script orchestrates user interaction and data ingestion by:

- prompting the user to upload a spreadsheet via `google.colab.files.upload()`
- parsing the uploaded asset into a `pandas.DataFrame`
- supporting `.csv`, `.xlsx`, and `.xls` input formats
- extracting the DataFrame column schema through `df.columns.tolist()`
- invoking the hybrid retrieval and re-ranking workflow on the extracted headers

This phase converts raw spreadsheet metadata into a normalized set of candidate mappings.

### 5. Result rendering

`display_mapped_results(results)` renders the final alignment output in a concise diagnostic format:

```
input_header -> matched_field [score]
```

Each line includes a normalized input field, the selected ontology label, and the cross-encoder confidence score.

## Execution

1. Open `crossencoder (1).py` in a Colab-compatible Python environment.
2. Ensure dependencies are installed:

```bash
pip install sentence-transformers pandas torch
```

3. Run the script.
4. Upload a `.csv`, `.xlsx`, or `.xls` file when prompted.
5. Inspect the ranked header-to-field mappings.

## Implementation notes

- The pipeline is designed for interactive use in Google Colab due to `google.colab.files`.
- The mapping is restricted to the predefined `docs` taxonomy in `integrate_file_and_models()`.
- The hyperparameter `k=3` controls the retrieval fan-out before cross-encoder re-ranking.

## Files

- `crossencoder (1).py` - core implementation of the hybrid retrieval and ranking pipeline.
- `README.md` - technical description of the end-to-end architecture.
