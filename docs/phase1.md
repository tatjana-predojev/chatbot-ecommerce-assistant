# Phase 1: data and a keyword baseline

Goal: one command builds the data for the shopping assistant, and one command scores a search method on
real Amazon queries. BM25 keyword search is the first method and the baseline that Phase 2 has to beat.

This phase runs on the laptop: no GPU, no paid API. Work one step per session: read the step, propose a
plan, wait for approval, implement, run the "done when" checks.

## Background: what the metrics mean

ESCI gives each query a list of up to 40 products, and people graded each product:

| Grade | Meaning for "vacuum cleaner" | Gain |
|---|---|---|
| Exact (E) | a vacuum cleaner that fits the query | 1.0 |
| Substitute (S) | a carpet sweeper | 0.1 |
| Complement (C) | vacuum bags | 0.01 |
| Irrelevant (I) | a coffee maker | 0.0 |

There are two different evaluations. Never mix their numbers in one column.

1. **Reranking:** sort only the graded products of a query. Every product has a grade, so the scores are
   reliable. This is the main evaluation. Metrics: nDCG over the whole list (the ESCI convention), nDCG@10,
   and MRR of the first Exact product.
2. **Retrieval:** search all 1.2 million US products. Most of them have no grade for the query, and an
   ungraded product counts as a miss even if it fits. Use Recall@10 and Recall@100 of the Exact products as a
   rough guide only.

nDCG over the whole list looks high for any method, because every list already holds many Exact products.
Always show it next to a random order, and look at nDCG@10 too.

## Step 1: Project setup

- `uv init` with Python 3.12, `pytest` in the `dev` group, and the folders listed in `CLAUDE.md`.
- `.gitignore`: `.env`, `.venv/`, `data/`, `runs/`, `__pycache__/`, `.idea/`, `logs/`.
- `.github/workflows/ci.yml`: on pull requests, `uv sync --locked` and `uv run pytest`. No downloads and no
  secrets in CI. Pin the actions to a commit.
- Extend the README: what the project is, its status, the data sources with their licences, and that it is not
  linked to Amazon.

Done when: CI is green on the pull request with one trivial test.

## Step 2: Load ESCI

`pipeline/esci.py` downloads two files into `data/raw/esci/` and checks their SHA-256:

| File | Size | SHA-256 |
|---|---|---|
| `shopping_queries_dataset_examples.parquet` | 51 MB | `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
| `shopping_queries_dataset_products.parquet` | 1.1 GB | `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |

URL: `https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/<file>`
(the files are in Git LFS, so a `raw.githubusercontent.com` link returns only a pointer).

It writes to `data/esci/`:

- `judgments.parquet`: `query_id, query, product_id, label, gain, split`, for `product_locale == "us"` and
  `small_version == 1`. `split` is `train`, `dev` or `test`. Assign `dev` by query, never by row.
- `products.parquet`: all US products with `product_id, title, brand, color, bullets, description`, missing
  text as an empty string.

Expected counts, checked on 28 December 2026:

| | Queries | Judgments |
|---|---|---|
| Official train (your `train` + `dev`) | 20,888 | 419,653 |
| Official test | 8,956 | 181,701 |

There are 1,215,854 US products. 47% have no description and 15% have no bullet points. The test grades are
43.9% E, 35.0% S, 4.5% C and 16.7% I.

Done when: the script prints these counts and fails if they differ. Tests on invented rows cover the filter,
the gain mapping, and that no query is in two splits.

## Step 3: Metrics

`eval/metrics.py` has pure functions for nDCG (with optional cutoff), MRR of the first Exact product and
Recall@k, plus:

- a bootstrap 95% confidence interval over queries (10,000 resamples, seed 0)
- a paired bootstrap for the difference between two methods on the same queries

A method is stored as a run: `runs/<method>_<split>.parquet` with `query_id, product_id, score`. Metrics read
runs and never call a model, so a new metric needs no new scoring. Break ties in the score with a seeded
random order, not with the file order, which may be related to the grades.

Edge cases to handle and test: a list shorter than k, all scores tied, a query with no Exact product (one
exists in the test split; its MRR is 0), and a query whose gains are all 0 (none exist; raise an error).

Done when: tests check each metric against values worked out by hand in the test, and `ndcg` agrees with
`sklearn.metrics.ndcg_score` on random lists without ties.

## Step 4: BM25 baseline

- `search/bm25.py` uses `bm25s` with `k1=1.2`, `b=0.75`, lowercasing, no stemming and no stop words. Build the
  index over all US products, because BM25 needs word frequencies from the whole catalogue.
- Compare two inputs on `dev`: title only, and title + brand + color + bullets.
- `eval/rerank.py --method <name> --split dev` scores the graded products, writes the run and prints the
  metrics. Include `random` as a method.
- `eval/retrieve.py --method bm25 --split dev` searches all US products and prints Recall@10 and Recall@100.
- Save the index to `data/index/` so that it is built once.

Reference values on the test split, measured on 28 December 2026 with these settings:

| Method | nDCG | nDCG@10 |
|---|---|---|
| Random order | 0.747 | 0.576 |
| BM25, title only | 0.819 | 0.693 |
| BM25, title + brand + color + bullets | 0.823 | 0.700 |

A [public project](https://github.com/jasirjru/shoprank) reports 0.820 and 0.694 for BM25 on titles. The ESCI
paper lists 0.675 for BM25 in English. Do not use that as a target: it was measured with a different setup
(one index for all three languages, default Terrier settings), and it is below a random order of the graded
products.

Tune nothing on `test`. Choose the input on `dev`, then run `random` and both BM25 variants once on `test` for
the table.

Done when: all three test nDCG values are within 0.005 of the reference, and `dev` results include Recall@10
and Recall@100.

## Step 5: Product details

`pipeline/metadata.py` adds price, rating and specifications from Amazon Reviews 2023, for the categories
`Home_and_Kitchen` and `Appliances`.

- Source: `https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_<Category>.jsonl`.
- Get the file sizes with a HEAD request, tell me, and wait for approval before the download.
- Stream the file line by line and keep only lines whose `parent_asin` is an ESCI US product. Do not store the
  raw file. Make the job resumable with HTTP range requests, starting again at a line boundary.
- Keep `parent_asin, main_category, categories, features, description, details, price, average_rating,
  rating_number, store`. Write `data/products/metadata.parquet`.
- Parse `price` into a number. The column is text on Hugging Face. Treat empty values, ranges and "from"
  prices as missing, and count each case.
- First run it on `Appliances`, which is much smaller, and show me five parsed rows in the terminal.

Then mark the home and kitchen queries. ESCI has no categories, so use the matched products: a query is
`home_kitchen` if at least 3 of its graded products have a known category and more than half of those are in
the two categories. The category of every matched product, including other categories, comes from
`asin2category.json` in the same Hugging Face dataset. Write `data/esci/query_segment.parquet` with
`home_kitchen`, `other` and `unknown`.

Expected: about 56,155 matched products in Home and Kitchen and 1,767 in Appliances, according to a
[published join](https://github.com/simonhearne/prod-vector-search). Overall that join covers 37% of ESCI's US
products, because `parent_asin` is one ID for all sizes and colors of a product. This does not affect the
ranking evaluation, which uses all graded products.

Done when: the matched counts are within 2% of the expected ones or the difference is explained, the share of
products with a usable price is reported, `eval/rerank.py --segment home_kitchen` works, and tests cover the
price parser and the query rule. If fewer than 300 test queries are `home_kitchen`, stop and ask me.

## Step 6: Reviews and the demo catalogue

`pipeline/reviews.py` streams `raw/review_categories/<Category>.jsonl` from the same source, with the same rules
as Step 5: check the size first, ask, resume, and never store the raw file.

- Keep reviews whose `parent_asin` is in `metadata.parquet` and has a usable price.
- A usable review has at least 40 characters of text after removing HTML. Drop repeated texts for the same
  product.
- Keep at most 20 reviews per product, by `helpful_vote`, then newest first. Do this while streaming, so that
  memory stays small.
- Store `review_id, parent_asin, rating, title, text, helpful_vote, verified_purchase, year`. Create `review_id`
  yourself, and never store `user_id`. Check the field names in the file, because the dataset's page uses both
  `helpful_vote` and `helpful_votes`.

`pipeline/catalogue.py` then builds the demo catalogue from products with a usable price and at least 5 usable
reviews, sampled to 20,000 with seed 0 if there are more. It writes `data/catalogue/products.parquet` and
`data/catalogue/reviews.parquet`.

Report in `results/data.md`: the count after every filter, the price distribution (median, 5th and 95th
percentile), reviews per product, star ratings of the kept reviews, and the ten largest subcategories. Say
that choosing the most helpful reviews is not a neutral sample: compare its average rating with
`average_rating`.

Done when: the same seed gives the same catalogue twice, no product breaks the price or review rule, and
`results/data.md` contains numbers only, no review text. If fewer than 5,000 products remain, stop and ask me.

## Step 7: One command and the results page

- `uv run pipeline/build.py` runs Steps 2, 5 and 6 in order, skips what already exists, and prints the total
  download before it starts.
- `eval/report.py` writes `results/search.md` from the cached runs: one table for all test queries and one for
  `home_kitchen`, with nDCG, nDCG@10 and MRR and their confidence intervals, and the paired difference between
  each method and BM25 on titles. Recall from the retrieval evaluation goes in a separate table, labelled as
  `dev`. Phase 2 adds its rows here.
- The README links to `results/search.md` and `results/data.md` and lists the commands.
- Look at 20 `dev` queries where BM25 has the lowest nDCG@10, and describe the kinds of failure in
  `results/search.md` in your own words, for example synonyms, "without" queries, or accessories ranked above
  the product. Do not copy product texts.

Done when: on a clean `data/` folder, `build.py` finishes and `eval/rerank.py` plus `eval/report.py` recreate the
tables.

## Deliverable

`results/search.md` and `results/data.md`, linked from the README, and three sentences that answer: how much
better is BM25 than a random order, is home and kitchen easier or harder than the rest, and which kinds of
queries does keyword search fail on? The last answer is what semantic search should fix in Phase 2.
