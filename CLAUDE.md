# chatbot-ecommerce-assistant

Portfolio project for AI engineer roles: a chatbot that finds products and answers questions about them,
in English and German, using public Amazon data. The focus is search: keyword, semantic and hybrid search,
reranking, and RAG over specifications and reviews. The README is the public summary of results, so keep it
accurate.

## Fixed choices (do not change without asking)

- Seed: `0` everywhere.
- Ranking data: Amazon ESCI, small version, locale `us`. Use its own `train` / `test` split. `dev` is 10% of
  the `train` queries (seed 0).
- `test` is for final numbers only: one scored run per method, never for tuning or for choosing between
  variants. Everything else uses `dev`.
- Ranking gains: Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0.0. nDCG uses linear gains and a
  log2 discount.
- Product details and reviews: Amazon Reviews 2023, categories `Home_and_Kitchen` and `Appliances` only,
  joined on ESCI `product_id` = `parent_asin`.
- Demo catalogue: up to 20,000 products that have a price and at least 5 usable reviews, with at most 20
  reviews each.
- Product text for every embedding model and reranker: title, brand, color and bullets, cut at 256 tokens.
- From Phase 2: Qdrant in Docker; embeddings BGE-M3, Qwen3-Embedding-0.6B and OpenAI
  `text-embedding-3-small`; rerankers bge-reranker-v2-m3 and Qwen3-Reranker-0.6B.
- From Phase 3: chat model OpenAI `gpt-6-luna`, compared once with self-hosted Qwen3-4B; Chainlit; plain
  Python, no agent framework. OpenAI is the only paid API. GPU work runs on Modal (L4).

## Layout

- `pipeline/`: download, join and build scripts. `pipeline/build.py` runs them all.
- `search/`: rankers and retrievers.
- `eval/`: metrics and evaluation scripts.
- `gpu/`: Modal apps for embedding, reranking and fine-tuning (from Phase 2).
- `data/`, `runs/`: downloaded data, derived tables and cached scores. Git-ignored.
- `results/`: committed summaries and figures (numbers only, no product or review text).
- `tests/`: pytest, on small invented examples.
- `docs/phase<N>.md`: phase specs. Done: `docs/phase1.md`, `docs/phase2.md`.

## Commands

- `uv sync`: install the dependencies.
- `uv run pytest`: run the tests.
- `uv run pipeline/build.py`: run all the pipeline scripts below in order, skipping finished steps.
- `uv run pipeline/esci.py`: download ESCI (1.2 GB) and write `data/esci/`.
- `uv run pipeline/metadata.py`: stream the product details (12 GB, not stored) and write
  `data/products/metadata.parquet`. Continues after an interruption.
- `uv run pipeline/segments.py`: download the product categories (1.2 GB) and write
  `data/esci/query_segment.parquet`.
- `uv run pipeline/reviews.py`: stream the reviews (32 GB, not stored) and write `data/products/reviews.parquet`.
  Continues after an interruption.
- `uv run pipeline/catalogue.py`: build the demo catalogue in `data/catalogue/` and write `results/data.md`.
- `uv run pipeline/embed.py --model <bge_m3|qwen3_emb|openai_small> --products <graded|all>`: embed the
  products and all `dev` and `test` queries into `data/vectors/<model>/`. Shows the missing rows and the cost;
  `--yes` starts the paid job (Modal or OpenAI). Continues after an interruption. `--smoke` measures an open
  model on 2,000 products first (paid, a few cents).
- `uv run eval/rerank.py --method <random|bm25_title|bm25_full|bge_m3|qwen3_emb|openai_small|hybrid|bge_rerank|qwen3_rerank|bge_rerank_ft> --split dev`:
  score the graded products. Add `--segment <home_kitchen|other|unknown>` to report only those queries. The embedding
  models need their vectors, `hybrid` needs the runs of `bm25_full` and `bge_m3`, the rerankers need their scores from
  `pipeline/rerank.py`. The final `test` runs of Phases 1 and 2 exist and must not be used to choose anything.
- `uv run eval/retrieve.py --method <bm25_title|bm25_full|bge_m3|hybrid|bge_rerank|qwen3_rerank|bge_rerank_ft>`: search all US products (`dev` only).
  `bge_m3` needs the vectors of `--products all` and takes about a minute. `hybrid` needs the runs of `bm25_full` and
  `bge_m3`. The rerankers sort the top 50 of `hybrid` and need the scores of `--pairs top50`.
- `uv run pipeline/rerank.py --model <bge_rerank|qwen3_rerank|bge_rerank_ft> --pairs <graded|top50>`: score pairs of a
  query and a product into `runs/rerankers/<model>/`. Works like `pipeline/embed.py`: shows the cost, `--yes` starts the
  paid Modal job, `--smoke` checks and measures the model first. `--split test` was only for the final numbers.
- `uv run pipeline/train.py`: fine-tune `bge_rerank` on the `train` queries as `bge_rerank_ft`, which is stored on the
  Modal Volume `shop-models`. `--smoke` trains 200 steps first, `--yes` starts or continues the paid run (3 hours, $3.21),
  `--clean` deletes the training pairs and checkpoints on Modal. Writes `results/reranker_training.json`.
- `uv run eval/latency.py --model <name> --device l4 --yes`: time to rerank 50 products (paid, a few cents). On the laptop:
  `uv run --group cpu eval/latency.py --model <name> --device cpu` (downloads the model, 9 to 20 minutes at full load).
- `uv run pipeline/german.py`: translate the home and kitchen queries into German and back with `gpt-6-luna`, into
  `data/german/queries.parquet`, and write `results/german_queries.json`. `--yes` starts the paid job (a few cents).
- `uv run eval/german.py`: compare the methods on the German `dev` queries and on those translated back to English. In
  this order: `pipeline/embed.py --model bge_m3 --german --yes`, `eval/german.py`, `pipeline/rerank.py --model
  <bge_rerank|bge_rerank_ft> --queries <german|back> --yes`, and `eval/german.py` again.
- `uv run eval/latency_query.py --part <qdrant|l4|openai|cpu>`: time to embed or translate a query and to search in
  Qdrant. `l4` and `openai` are paid (about a cent). `cpu` needs `uv run --group cpu` and downloads BGE-M3 (2.3 GB).
- `docker compose up -d`: start Qdrant on `localhost:6333`, with its storage in `data/qdrant/`. `docker compose stop`
  stops it. Tests that need Qdrant are skipped if it is not running.
- `uv run pipeline/index.py`: load the collections `catalogue` and `all_products` into Qdrant (about 8 minutes).
  Skips finished ones and continues after an interruption. Needs the BGE-M3 vectors of `--products all`.
- `uv run eval/qdrant.py`: measure Qdrant's accuracy and speed on `dev` and save them to `runs/qdrant_dev.json`.
- `uv run eval/report.py`: write the tables of `results/search.md` from the cached runs. The text outside the
  markers is written by hand.

Add the commands here as they come to exist.

## Rules for the coding agent

- Work one step per session: read the step, propose a plan, wait for approval, implement, then run the
  "done when" checks and `uv run pytest`.
- One step per branch and pull request. Commit messages say what changed and why.
- Ask before running anything that costs money or uses a GPU (OpenAI, Modal), and before any download over
  5 GB. Never leave a Modal app running.
- Never commit raw or derived Amazon data, including in tests, notebooks, logs or `results/`. Amazon Reviews
  2023 has no licence and is shared mainly for research. Never store its `user_id`.
- Cache downloads and scores. Do not repeat a download or an API call for something that already exists.
- If a number differs from the one a spec expects, report it and investigate. Do not adjust the metric or
  the data to match.
- Python 3.12, uv for dependencies, type hints, small pure functions, `argparse` CLIs runnable with
  `uv run`.
- Secrets go in `.env`, never committed.
