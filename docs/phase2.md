# Phase 2: semantic search and ranking

Goal: find out how much semantic search, hybrid search and reranking improve on BM25, and choose the search
setup for the assistant. Every method adds one row to `results/search.md`, scored in the same way as in Phase
1.

GPU work runs on a Modal L4, everything else on the laptop. Work one step per session: read the step, propose
a plan, wait for approval, implement, run the "done when" checks. Before each GPU or OpenAI run, show me the
estimated time and cost and wait for my go-ahead.

## Background

| Method | How it works | Cost at search time |
|---|---|---|
| BM25 | matches words | very low |
| Embedding model (bi-encoder) | turns the query and each product into a vector separately, then compares the vectors | low: product vectors are computed once |
| Hybrid | merges the BM25 ranking and the embedding ranking | low |
| Reranker (cross-encoder) | reads the query and one product together and gives a score | high: one model pass per product |

A search system therefore uses BM25 and embeddings to find 50 to 100 candidates, and a reranker to sort them.

Phase 1 gives the numbers to beat (BM25 on title, brand, color and bullets):

| | nDCG | nDCG@10 |
|---|---|---|
| `test`, all queries | 0.823 | 0.699 |
| `test`, home and kitchen | 0.819 | 0.675 |
| `dev`, all queries | 0.815 | 0.689 |

## Rules for this phase

- **`dev` for every choice.** Nothing scores `test` before Step 9. The `test` products may be embedded
  earlier, but not scored.
- **Same product text for every embedding model and reranker:** `title`, `brand`, `color` and `bullets`,
  joined as in `bm25_full`, cut at 256 tokens by the model's own tokenizer. For a reranker, 256 tokens include
  the query, and only the product text is cut. With OpenAI's tokenizer a product has 164 tokens on average,
  and 23% have more than 256 (measured on 6,000 products).
- **Cache everything.** Vectors go to `data/vectors/<model>/`, scores to `runs/`. A second call finds the
  existing file and does nothing. Save large jobs in parts, so that an interrupted job continues where it
  stopped.
- **Record how each result was made:** model name, Hugging Face revision, maximum length, instruction, library
  versions, GPU seconds and cost, in a JSON file next to the vectors or run.
- **Budget: at most $10 on Modal (inside the free $30 a month; raised from $6 before Step 7) and $1 on
  OpenAI.** Prices on 29 December 2026: L4 $0.000206 per second, CPU core $0.0000131 per second, memory
  $0.00000222 per GiB per second, `text-embedding-3-small` $0.02 per million tokens. Stop and ask if an
  estimate goes over a limit.

## Step 1: Embed the graded products

- `gpu/`: a Modal app `shop-embed` that takes texts and returns vectors, with a pinned image and a Volume for
  the model files. Use `sentence-transformers`, half precision, and batches of texts of similar length. Use
  functions that stop by themselves, not a deployed server.
- `search/text.py`: one function that builds the product text for all models.
- `search/embeddings.py`: load and save vectors, normalised to length 1, as `float16` with the product IDs.
- `pipeline/embed.py --model <name> --products graded|all`: embeds the products and all `dev` and `test`
  queries.

| Name | Model | Dimensions | Query instruction |
|---|---|---|---|
| `bge_m3` | `BAAI/bge-m3`, dense vectors only | 1,024 | none |
| `qwen3_emb` | `Qwen/Qwen3-Embedding-0.6B`, left padding | 1,024 | `Instruct: Given a shopping search query, retrieve products that match the query\nQuery:` |
| `openai_small` | OpenAI `text-embedding-3-small` | 1,536 | none |

Only queries get the instruction, never products. Keep this wording. Do not tune it.

`graded` means the 199,620 products graded in `dev` or `test`. For OpenAI this is about 28 million tokens, or
$0.60. Count the tokens and print the cost before the first call.

Do a smoke test first: 2,000 products per open model. Report products per second, the expected time and cost
for `graded` and for all 1.2 million products, and the share of products that are cut.

Done when: all three models have vectors for all graded products and all `dev` and `test` queries, tests cover
the text builder, the cache and the row order, and the same text embedded in two different batches gives a
cosine similarity above 0.999.

## Step 2: Score the embedding models

- Add the three models to `eval/rerank.py`. The score is the cosine similarity of the query and the product.
- Compare them with each other and with `bm25_full` on `dev`: nDCG, nDCG@10 and MRR with intervals, and the
  paired differences. Also show home and kitchen, and the "without" queries.
- Choose the **best open model** by nDCG on `dev`. If the difference between the two includes 0, take the one
  that is faster on the L4.
- If `openai_small` is clearly better than the best open model, stop and ask me. Using it for search would
  mean embedding every product and query with OpenAI, about $4 for the whole catalogue.

Done when: `dev` results exist for all three, and the choice and its reason are written down in the code, as
for `bm25_full` in `search/bm25.py`.

## Step 3: Search the whole catalogue

- Embed all 1,215,854 US products with the chosen open model only. Use the estimate from Step 1 and ask first.
  Expect about 2.5 GB of `float16` vectors.
- Add the model to `eval/retrieve.py` with exact search: compare each query with every product, in blocks,
  with `numpy` on the laptop. Exact search is the reference for Qdrant in Step 5.
- Report Recall@10 and Recall@100 on `dev` next to BM25.
- Report how many of the Exact products in the top 100 are found only by BM25, only by the embeddings, or by
  both. This shows whether hybrid search can help.

Recall is still a rough guide. Most products have no grade, and graded products came from Amazon's own search,
so a new method can look worse than it is.

Done when: both recall values are in the `dev` table, and the overlap is reported.

## Step 4: Hybrid search

`search/fusion.py` merges two rankings with weighted reciprocal rank fusion (RRF). Use the formula of Qdrant,
with the rank starting at 1:

    score = sum over the methods of 1 / (k - 1 + rank / weight)

This is not the common textbook form, `weight / (k + rank)`. It was checked against Qdrant 1.21.0. Using the
same formula makes the evaluation match the real search.

- Combine `bm25_full` with the chosen open model. Try `k` 10 and 60, and embedding weights 1, 2, 3 and 5 with
  a BM25 weight of 1: eight combinations, on `dev` only.
- In the reranking evaluation, rank inside each query's graded list, and leave products with a BM25 score of 0
  out of the BM25 ranking, as a real search does. In the retrieval evaluation, merge the top 100 of both
  methods.
- Choose the combination by nDCG on `dev`. Then check Recall@100 on `dev`. If it is lower than for the better
  single method, stop and show me both tables.

Done when: tests check the formula against values worked out by hand, including a product that only one method
found, and the eight results are in a table. If hybrid is not better than embeddings alone, say so. That is a
valid result.

## Step 5: Qdrant

- `docker-compose.yml` with `qdrant/qdrant` pinned to 1.21.0, storage in `data/qdrant/`, and telemetry turned
  off (`QDRANT__TELEMETRY_DISABLED=true`).
- `pipeline/index.py` loads two collections:
  - `catalogue`: the 20,000 demo products, with price, brand, rating and subcategory as payload, and an index
    on price. The vectors already exist from Step 3.
  - `all_products`: all US products, with vectors on disk and `int8` quantization in memory. This one is for
    learning how approximate search behaves at a realistic size.
- Each product has a `dense` vector and a `bm25` sparse vector. Give the sparse vector the `IDF` modifier and
  these values, with the tokenizer of `search/bm25.py`:

      document: tf / (tf + 1.2 * (1 - 0.75 + 0.75 * length / average_length))
      query:    how often the word occurs in the query

  On a sample of 20,000 products this gave the same scores as `bm25s` (difference below 0.001 for 195
  queries).
- `search/qdrant.py`: one hybrid query with two `prefetch` parts of 100, merged with `RrfQuery` using the
  weights of Step 4, and an optional price limit. A `query_filter` on the main query also applies to both
  parts, so set it once.
- Measure on `dev` with `all_products`: the share of the exact top 10 that Qdrant finds (dense search only),
  and the median and 95th percentile latency, for `hnsw_ef` 64, 128 and 256.

If loading `all_products` takes more than two hours or fills the memory, stop and tell me. A sample of 300,000
products is enough to learn the same thing.

Done when: `docker compose up` and one command fill both collections, a search with a price limit returns no
product above it, and tests check that `search/fusion.py` and Qdrant give the same order for the same input.
Tests that need Qdrant are skipped in CI.

## Step 6: Rerankers

- Modal app `shop-rerank`, with `CrossEncoder` from `sentence-transformers`: `BAAI/bge-reranker-v2-m3`
  (`bge_rerank`) and `Qwen/Qwen3-Reranker-0.6B` (`qwen3_rerank`). Give Qwen the instruction "Given a shopping
  search query, judge whether the product matches the query".
- Check each model with ten invented pairs before the full run: a matching product must score higher than an
  unrelated one. Wrong padding or a wrong prompt gives numbers that look fine but are not.
- Score the graded products of `dev`. Also rerank the top 50 of hybrid search on `dev` and report Recall@10
  before and after.
- Measure the time to rerank 50 products for one query, on the L4 and on the laptop CPU: median and 95th
  percentile over 50 queries, after a warm-up.

Reference: a [public project](https://github.com/jasirjru/shoprank/blob/main/docs/lab_notebook.md) reports on
its own `dev` split 0.859 nDCG for bge-reranker-v2-m3 and 0.854 for Qwen3-Reranker-0.6B, both untuned and with
a general instruction for Qwen. Its queries differ from yours, so expect similar values, not equal ones. If
you are more than 0.015 away, investigate before going on.

Done when: both rerankers are in the `dev` table with their latency.

## Step 7: Fine-tune a reranker

Train `bge-reranker-v2-m3` on the 18,799 `train` queries with 377,685 graded pairs, as `bge_rerank_ft`.

- Label = the gain (1.0, 0.1, 0.01, 0.0), with `BinaryCrossEntropyLoss`. Every query already has Substitutes,
  Complements and Irrelevant products that Amazon's search returned, and these are the hard negatives. Do not
  add random ones.
- Hold out 5% of the `train` queries (seed 0) to choose the checkpoint. Do not use `dev` for that, so that
  `dev` stays a fair comparison with the other methods.
- Start with learning rate 2e-5, 10% warm-up, batch size 32, `bf16`, at most 2 epochs, a check every quarter
  epoch, and stop after three checks without improvement. Save checkpoints to a Volume, so that the job can
  continue.
- Do a smoke test of 200 steps first. Report pairs per second and the expected time and cost, then ask.
- One training run. Try a second setting only if the first fails, and tell me why.

Reference: the same public project scores 0.887 on `test` with five fine-tuned DeBERTa models, and 0.854 with
a small fine-tuned MiniLM model that follows Amazon's own recipe. A small gain, or none, is still a result.

Done when: `results/reranker_training.json` has the settings, curve, time and cost, the model is saved on the
Volume, and `dev` shows the paired difference between the tuned and the untuned model, for all queries and for
home and kitchen.

## Step 8: German queries

ESCI has no German queries, so translate English ones and keep the grades.

- Sample 300 `dev` and 300 `test` queries of the `home_kitchen` segment that do not contain non-English text
  (seed 0). If `dev` has fewer than 300, use all of them. Do not score anything on `test` in this step.
- Translate them with `gpt-6-luna` as a German shopper would type them: short, brand names and sizes
  unchanged. Translate each query once and save it in `data/german/queries.parquet`, so that every method gets
  the same queries. Nobody corrects them by hand.
- Check them automatically: no empty answers, and every number of the English query is still
  there. Report how many fail, and how many are identical to the English query. Translate the failed ones once
  more, and drop those that fail again.
- On the German `dev` queries, compare BM25, the chosen embedding model, hybrid search and the best reranker.
  Show each score next to the score of the same queries in English.
- Add one more variant: `gpt-6-luna` translates the German query to English first, and then the English setup
  runs.
- Choose the setup for German on `dev`. It may differ from the English one, because BM25 finds few German
  words in English product texts.

Say two limits next to the German numbers:

- The queries are machine translations that no person checked, so a lower score can come from a bad translation
  as well as from the search. Real German questions follow in Phase 4 (xPQA).
- The last variant has an unfair advantage: it translates back a text that came from English.

Done when: the German `dev` table is complete, the setup for German is chosen, and the results of the automatic
check are reported.

## Step 9: Final numbers and the results page

Now score `test`, once per method, in this order: the three embedding models, hybrid, the two untuned
rerankers and the tuned one. Then the German `test` queries with the same methods as in Step 8. Show me the
list and the cost before you start. Nothing is chosen or changed after this.

`eval/report.py` adds to `results/search.md`:

- the new rows in the tables of Phase 1, with paired differences from `bm25_full` instead of `bm25_title`
- a German table, labelled "machine-translated queries, not checked by a person", with the English score of the
  same queries next to it
- a table with latency (median and 95th percentile, and on which hardware) and cost per 1,000 searches for
  each method: query embedding, search, and reranking of 50 products
- the "without" table on `dev`, with the best embedding model and the best reranker added
- the groups of failures from Phase 1: for the same 20 queries, how many now have a clearly better nDCG@10, by
  group

State the chosen setup for English and for German at the top, with its interval. If the best method is too
slow for a chat, say what the assistant will use instead and how much quality that costs.

Update the README: status, results, commands and the new setup needs (Docker, Modal, OpenAI key).

Done when: `eval/report.py` recreates every table from cached runs, no Modal app is running, the total cost of
the phase is reported, and the README matches the results page.

## Deliverable

`results/search.md` with every method in both languages, and four sentences that answer: how much do
embeddings, hybrid search and reranking each add over BM25, was fine-tuning worth its cost, how much is lost
in German, and which setup does the assistant use in Phase 3?
