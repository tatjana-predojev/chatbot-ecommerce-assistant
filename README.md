# Shopping assistant chatbot

A portfolio project: a chatbot that finds products and answers questions about them, in English and German,
using public Amazon data. The focus is search: keyword, semantic and hybrid search, reranking, and
retrieval-augmented generation (RAG) over product specifications and reviews.

## Status

Phase 1 is in progress: building the data and a BM25 keyword search baseline
([spec](docs/phase1.md)). There are no results and no chatbot yet.

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if it is missing.

```bash
uv sync         # install the dependencies
uv run pytest   # run the tests
```

To download the search queries and products (1.2 GB) and build the tables in `data/esci/`:

```bash
uv run pipeline/esci.py
```

## Data sources

| Dataset | Used for | Licence |
|---|---|---|
| [Amazon ESCI (Shopping Queries Dataset)](https://github.com/amazon-science/esci-data) | search queries with graded products | Apache 2.0 |
| [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab) | product details and reviews | none stated; shared mainly for research |

This repository contains no Amazon data, raw or derived, only code and summary numbers.

This project is not affiliated with, endorsed by or sponsored by Amazon.
