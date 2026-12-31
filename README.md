# Shopping assistant chatbot

A portfolio project: a chatbot that finds products and answers questions about them, in English and German,
using public Amazon data. The focus is search: keyword, semantic and hybrid search, reranking, and
retrieval-augmented generation (RAG) over product specifications and reviews.

## Status

Phases 1 and 2 are finished: the data and a BM25 keyword search baseline ([spec](docs/phase1.md)), and semantic search,
hybrid search, reranking and German queries ([spec](docs/phase2.md)). The chatbot does not exist yet.

## Results so far

- [Search results](results/search.md): how well each method ranks the products
- [Demo catalogue in numbers](results/data.md): 20,000 products with 344,866 reviews

How well each method sorts the graded products of 8,956 real Amazon queries that were not used to choose anything:

| Method | nDCG@10 [95% interval] | Time per search |
|---|---|---|
| Random order | 0.580 [0.576, 0.585] | |
| BM25 keyword search | 0.699 [0.694, 0.703] | 6 ms |
| Embeddings, Qwen3-Embedding-0.6B | 0.728 [0.723, 0.732] | 56 ms |
| Hybrid, BM25 + BGE-M3 | 0.729 [0.725, 0.734] | 25 ms |
| Embeddings, BGE-M3 | 0.738 [0.734, 0.742] | 24 ms |
| Embeddings, OpenAI `text-embedding-3-small` | 0.747 [0.743, 0.751] | 143 ms |
| Hybrid + Qwen3-Reranker-0.6B | 0.757 [0.753, 0.761] | 948 ms |
| Hybrid + bge-reranker-v2-m3 | 0.765 [0.761, 0.769] | 247 ms |
| **Hybrid + bge-reranker-v2-m3, fine-tuned** | **0.800 [0.796, 0.804]** | 247 ms |

The times are medians over all 1.2 million products, with the open models on an Nvidia L4 and Qdrant on a laptop. In the
rows with a reranker, it sorts all graded products for the nDCG, and the 50 best products of hybrid search for the time.

- **The assistant will use the last row.** Hybrid search sorts worse than BGE-M3 alone, but it finds more of the relevant
  products in the whole catalogue (Recall@100 is 0.536 against 0.490 on the development queries), which the reranker then
  sorts.
- **Fine-tuning paid off.** Three hours of training on an L4 for $3.21, on 358,789 graded pairs, add 0.035 to nDCG@10
  ([settings and curve](results/reranker_training.json)). In the whole catalogue, its Recall@10 is slightly lower (0.312
  against 0.320 on the development queries).
- **German queries are translated to English first.** On 300 home and kitchen queries, nDCG@10 is then 0.746, against 0.728
  without translation and 0.759 for the same queries in English. The queries are machine translations of English ones that
  no person checked, which favours this setup.
- **The reranker needs a GPU.** On a laptop CPU it takes almost a minute per query. Hybrid search alone works there, but
  its nDCG@10 is 0.071 lower.
- **Keyword search fails** on queries with "without", on misspellings, and when the product uses other words than the
  query. Of the 20 worst cases, 16 are now clearly better.

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if it is missing. The data and BM25 need nothing
else. The other parts of Phase 2 need [Docker](https://docs.docker.com/get-docker/) for Qdrant, a [Modal](https://modal.com)
account for the GPU jobs, and an OpenAI key. Running all of Phase 2 cost $8.19 on Modal and $0.63 on OpenAI.

```bash
uv sync         # install the dependencies
uv run pytest   # run the tests
```

To build all the data (46.8 GB of downloads, of which 2.4 GB is stored):

```bash
uv run pipeline/build.py
```

It runs these steps, skips those that are finished, and continues after an interruption. Each can also be run
alone:

| Script | Download | Result |
|---|---|---|
| `pipeline/esci.py` | 1.2 GB | search queries, grades and products |
| `pipeline/metadata.py` | 12.1 GB, not stored | prices, ratings and specifications |
| `pipeline/segments.py` | 1.2 GB | which queries are about home and kitchen |
| `pipeline/reviews.py` | 32.3 GB, not stored | up to 20 reviews per product |
| `pipeline/catalogue.py` | none | the demo catalogue and `results/data.md` |

To evaluate a search method (`random`, `bm25_title` or `bm25_full`; `eval/rerank.py` also takes the embedding
models below, and `eval/retrieve.py` takes `bge_m3`; both take `hybrid` and the rerankers):

```bash
uv run eval/rerank.py --method bm25_full --split dev   # sort the graded products of each query
uv run eval/retrieve.py --method bm25_full             # search all 1.2 million US products
uv run eval/report.py                                  # write the tables of results/search.md from saved runs
```

Add `--segment home_kitchen` to `eval/rerank.py` to report only the home and kitchen queries.

The first run of a BM25 method builds its index, which takes up to two minutes and 7 GB of memory.

To embed the products graded in `dev` or `test`, and their queries (`bge_m3`, `qwen3_emb` or `openai_small`):

```bash
uv run pipeline/embed.py --model bge_m3 --smoke   # measure speed and cost on a GPU, a few cents
uv run pipeline/embed.py --model bge_m3           # show what is missing and the expected cost
uv run pipeline/embed.py --model bge_m3 --yes     # start the paid job
```

With `--products all` it embeds all 1.2 million products, which `eval/retrieve.py --method bge_m3` needs. For BGE-M3
this takes about an hour, $1.40 in total and 2.4 GB of disk space.

The open models run on [Modal](https://modal.com) and need `uv run modal setup` once. The OpenAI model has no
smoke test and needs `OPENAI_API_KEY` in a `.env` file.

To score products with a reranker (`bge_rerank`, `qwen3_rerank` or, after training, `bge_rerank_ft`), also on Modal:

```bash
uv run pipeline/rerank.py --model bge_rerank --smoke                 # check the model and measure its speed
uv run pipeline/rerank.py --model bge_rerank --pairs graded --yes    # the graded products of the dev queries
uv run pipeline/rerank.py --model bge_rerank --pairs top50 --yes     # the 50 best products of hybrid search
uv run eval/latency.py --model bge_rerank --device l4 --yes          # the time for 50 products
```

The first two models together cost about $0.90 for the `dev` queries. With `--split test` they score the `test` queries,
which are only for the final numbers. The time on a laptop CPU needs PyTorch, which is not installed by default:
`uv run --group cpu eval/latency.py --model bge_rerank --device cpu`.

To fine-tune `bge_rerank` on the training queries as `bge_rerank_ft`, which is stored on a Modal Volume:

```bash
uv run pipeline/train.py --smoke   # train 200 steps to measure speed and cost, $0.27
uv run pipeline/train.py --yes     # start or continue the training, 3 hours and $3.21
uv run pipeline/train.py --clean   # delete the training pairs and checkpoints on Modal, but not the model
```

The time to embed or translate a query and to search in Qdrant is measured by `eval/latency_query.py`, with `--part qdrant`,
`l4`, `openai` or `cpu`.

To translate the home and kitchen queries into German and compare the methods on them (OpenAI and Modal, about $0.30):

```bash
uv run pipeline/german.py --yes                                           # translate into German and back
uv run pipeline/embed.py --model bge_m3 --german --yes                    # embed the translated queries
uv run eval/german.py                                                     # BM25, BGE-M3 and hybrid search
uv run pipeline/rerank.py --model bge_rerank_ft --queries german --yes    # also bge_rerank, and --queries back
uv run eval/german.py                                                     # all methods
```

To search with [Qdrant](https://qdrant.tech), you need Docker and the BGE-M3 vectors of all products:

```bash
docker compose up -d           # start Qdrant, which stores its data in data/qdrant/
uv run pipeline/index.py       # load the demo catalogue and all products, about 8 minutes and 5 GB of disk space
uv run eval/qdrant.py          # compare it with exact search and measure its speed
```

## Data sources

| Dataset | Used for | Licence |
|---|---|---|
| [Amazon ESCI (Shopping Queries Dataset)](https://github.com/amazon-science/esci-data) | search queries with graded products | Apache 2.0 |
| [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab) | product details and reviews | none stated; shared mainly for research |

This repository contains no Amazon data, raw or derived, only code and summary numbers.

This project is not affiliated with, endorsed by or sponsored by Amazon.
