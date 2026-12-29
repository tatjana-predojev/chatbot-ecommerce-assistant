# Shopping assistant chatbot

A portfolio project: a chatbot that finds products and answers questions about them, in English and German,
using public Amazon data. The focus is search: keyword, semantic and hybrid search, reranking, and
retrieval-augmented generation (RAG) over product specifications and reviews.

## Status

Phase 1 is in progress: building the data and a BM25 keyword search baseline
([spec](docs/phase1.md)). The BM25 baseline runs and the demo
catalogue is built ([its numbers](results/data.md)). The search results page and the chatbot do not exist yet.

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

To add prices, ratings and specifications for home and kitchen products, and to mark the home and kitchen
queries:

```bash
uv run pipeline/metadata.py   # streams 12 GB and keeps only the matching products
uv run pipeline/segments.py   # downloads 1.2 GB
```

To add reviews and build the demo catalogue for the chatbot:

```bash
uv run pipeline/reviews.py     # streams 32 GB and keeps up to 20 reviews per product
uv run pipeline/catalogue.py   # writes data/catalogue/ and results/data.md
```

To evaluate a search method (`random`, `bm25_title` or `bm25_full`):

```bash
uv run eval/rerank.py --method bm25_full --split dev   # sort the graded products of each query
uv run eval/retrieve.py --method bm25_full             # search all 1.2 million US products
```

Add `--segment home_kitchen` to `eval/rerank.py` to report only the home and kitchen queries.

The first run of a BM25 method builds its index, which takes up to two minutes and 7 GB of memory.

## Data sources

| Dataset | Used for | Licence |
|---|---|---|
| [Amazon ESCI (Shopping Queries Dataset)](https://github.com/amazon-science/esci-data) | search queries with graded products | Apache 2.0 |
| [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab) | product details and reviews | none stated; shared mainly for research |

This repository contains no Amazon data, raw or derived, only code and summary numbers.

This project is not affiliated with, endorsed by or sponsored by Amazon.
