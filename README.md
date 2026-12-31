# Shopping assistant chatbot

A portfolio project: a chatbot that finds products and answers questions about them, in English and German,
using public Amazon data. The focus is search: keyword, semantic and hybrid search, reranking, and
retrieval-augmented generation (RAG) over product specifications and reviews.

## Status

Phase 1 is finished: the data and a BM25 keyword search baseline ([spec](docs/phase1.md)). Phase 2, semantic search
and ranking, is in progress ([spec](docs/phase2.md)): three embedding models, hybrid search and
two rerankers are compared, one reranker is fine-tuned, BGE-M3 is the chosen embedding model,
and the methods are compared on German queries.
The chatbot does not exist yet.

## Results so far

- [Search results](results/search.md): how well each method ranks the products
- [Demo catalogue in numbers](results/data.md): 20,000 products with 344,866 reviews

BM25 is clearly better than a random order of the graded products: nDCG@10 is 0.699 against 0.580 on 8,956 test
queries. Home and kitchen queries are harder than the rest: BM25 gains 0.085 over a random order there, and 0.123
in other categories. Keyword search fails on queries with "without", on misspellings, and when the product uses
other words than the query.

Embedding models rank clearly better than BM25. On the 2,089 development queries, nDCG@10 is 0.737 for BGE-M3,
0.727 for Qwen3-Embedding-0.6B and 0.746 for OpenAI `text-embedding-3-small`, against 0.689 for BM25. The assistant
will use BGE-M3: OpenAI is only slightly better, not on home and kitchen queries, and needs a paid call for every
search. The final numbers on the test queries follow at the end of Phase 2.

Searching all 1.2 million products, BGE-M3 finds more of the products graded Exact in its top 100 than BM25 (recall
0.490 against 0.456), but not in its top 10. Each method finds products that the other misses: together their top 100s
reach 0.596.

Hybrid search merges both rankings. It finds more relevant products in the whole catalogue than BGE-M3 alone (recall in
the top 100 is 0.536 against 0.490), but it sorts the graded products worse (nDCG@10 is 0.721 against 0.737). It is
therefore useful for finding candidates, which a reranker can then sort.

Rerankers, which read the query and the product together, sort best. On the development queries, nDCG@10 is 0.764 for
bge-reranker-v2-m3 and 0.758 for Qwen3-Reranker-0.6B, both without training on this data. Sorting the top 50 of hybrid
search with bge-reranker-v2-m3 raises the recall in the top 10 from 0.271 to 0.320. It takes 0.22 seconds per query on
an Nvidia L4, but about 50 seconds on a laptop CPU, so a reranker of this size needs a GPU.

Fine-tuning bge-reranker-v2-m3 on 358,789 graded pairs of the ESCI training queries raises nDCG@10 on the development
queries from 0.764 to 0.798, and from 0.777 to 0.816 on home and kitchen queries. The largest gain is on queries with
"without", from 0.625 to 0.733. Training took 3 hours on an L4 and cost $3.21
([settings and curve](results/reranker_training.json)). In the whole catalogue it does not help: the recall in the top 10
is 0.312, against 0.320 without fine-tuning. The tuned model puts more products without a grade in the top 10, and these
count as misses, so this data cannot show whether its results are really worse there.

German queries work worse than English ones if they are searched directly. On 190 development queries about home and
kitchen, translated by a language model and not checked by a person, nDCG@10 of the fine-tuned reranker is 0.745,
against 0.815 for the same queries in English. BM25 loses most, because the product texts are English. If the German
query is first translated to English, nDCG@10 is 0.811, and the recall in the top 10 of the whole catalogue is 0.288
instead of 0.156. The assistant will therefore translate German queries first. This comparison favours translation,
because the German queries were made from English ones.

In Qdrant, hybrid search over all 1.2 million products takes 11 ms per query on a laptop (median, without the embedding
of the query) and has the same recall as the exact calculation. Its approximate vector search finds 96% of the exact
top 10.

## Setup

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if it is missing.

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
models below, on `dev` only, and `eval/retrieve.py` takes `bge_m3`; both take `hybrid` and the rerankers):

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

The first two models together cost about $0.90. The time on a laptop CPU needs PyTorch, which is not installed by default:
`uv run --group cpu eval/latency.py --model bge_rerank --device cpu`.

To fine-tune `bge_rerank` on the training queries as `bge_rerank_ft`, which is stored on a Modal Volume:

```bash
uv run pipeline/train.py --smoke   # train 200 steps to measure speed and cost, $0.27
uv run pipeline/train.py --yes     # start or continue the training, 3 hours and $3.21
uv run pipeline/train.py --clean   # delete the training pairs and checkpoints on Modal, but not the model
```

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
