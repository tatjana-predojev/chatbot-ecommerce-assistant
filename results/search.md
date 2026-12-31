# Search results

How well each search method ranks products for real Amazon queries, measured on Amazon ESCI. An order that puts
the best products first has an nDCG of 1. The gains are Exact 1.0, Substitute 0.1, Complement 0.01 and
Irrelevant 0.

## Main results of Phase 1

- **BM25 is clearly better than a random order**, with an nDCG@10 of 0.699 against 0.580 on the test queries.
  Searching the brand, color and bullet points as well as the title adds a little (+0.007).
- **Home and kitchen is harder for BM25 than other categories.** It gains 0.085 over a random order there, and
  0.123 in the other categories.
- **BM25 fails on "without" queries**, where it is no better than a random order. It also fails on misspellings
  and when the product uses other words than the query.

<!-- tables: written by eval/report.py, do not edit -->

## Ranking the graded products, `test`

Each method sorts the up to 40 graded products of a query. The brackets are 95% bootstrap intervals over the
queries. A difference is clear if its interval does not include 0.

### All 8,956 test queries

| Method | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | 0.748 [0.745, 0.752] | 0.580 [0.576, 0.585] | 0.615 [0.608, 0.622] |
| BM25, title only | 0.819 [0.815, 0.822] | 0.692 [0.688, 0.696] | 0.752 [0.745, 0.759] |
| BM25, title + brand + color + bullets | 0.823 [0.820, 0.826] | 0.699 [0.694, 0.703] | 0.757 [0.751, 0.764] |

| Difference from BM25, title only | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | -0.070 [-0.074, -0.067] | -0.112 [-0.117, -0.107] | -0.137 [-0.146, -0.128] |
| BM25, title + brand + color + bullets | +0.004 [+0.002, +0.006] | +0.007 [+0.004, +0.010] | +0.005 [-0.001, +0.011] |

### The 785 home and kitchen test queries

| Method | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | 0.765 [0.754, 0.776] | 0.590 [0.575, 0.605] | 0.635 [0.610, 0.659] |
| BM25, title only | 0.813 [0.802, 0.823] | 0.665 [0.649, 0.680] | 0.728 [0.704, 0.751] |
| BM25, title + brand + color + bullets | 0.819 [0.808, 0.830] | 0.675 [0.658, 0.691] | 0.739 [0.715, 0.762] |

| Difference from BM25, title only | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | -0.048 [-0.058, -0.037] | -0.074 [-0.091, -0.058] | -0.093 [-0.124, -0.063] |
| BM25, title + brand + color + bullets | +0.007 [+0.000, +0.013] | +0.010 [+0.000, +0.020] | +0.011 [-0.010, +0.032] |

### Home and kitchen against other categories, nDCG@10

A random order shows how many good products the lists already hold, so compare the last column. Queries whose
category is unknown are left out.

| Queries | Number | Random order | BM25, title + brand + color + bullets | Difference |
| --- | --- | --- | --- | --- |
| Home and kitchen | 785 | 0.590 [0.575, 0.605] | 0.675 [0.658, 0.691] | +0.085 [+0.068, +0.101] |
| Other categories | 6,321 | 0.569 [0.563, 0.574] | 0.692 [0.686, 0.697] | +0.123 [+0.117, +0.130] |

## Ranking the graded products, `dev`

These numbers are used to choose between methods. The final numbers are those on `test`.

### All 2,089 dev queries

| Method | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | 0.744 [0.737, 0.751] | 0.575 [0.565, 0.584] | 0.607 [0.591, 0.622] |
| BM25, title + brand + color + bullets | 0.815 [0.808, 0.821] | 0.689 [0.679, 0.698] | 0.734 [0.720, 0.749] |
| BGE-M3 | 0.845 [0.839, 0.851] | 0.737 [0.728, 0.745] | 0.801 [0.787, 0.814] |
| Qwen3-Embedding-0.6B | 0.837 [0.831, 0.844] | 0.727 [0.718, 0.736] | 0.784 [0.770, 0.797] |
| OpenAI text-embedding-3-small | 0.850 [0.844, 0.857] | 0.746 [0.738, 0.755] | 0.804 [0.791, 0.817] |
| Hybrid, BM25 + BGE-M3 | 0.834 [0.828, 0.840] | 0.721 [0.712, 0.730] | 0.777 [0.763, 0.790] |
| bge-reranker-v2-m3 | 0.861 [0.855, 0.867] | 0.764 [0.755, 0.773] | 0.826 [0.813, 0.838] |
| Qwen3-Reranker-0.6B | 0.856 [0.850, 0.862] | 0.758 [0.749, 0.766] | 0.818 [0.805, 0.831] |
| bge-reranker-v2-m3, fine-tuned | 0.879 [0.873, 0.885] | 0.798 [0.789, 0.806] | 0.855 [0.843, 0.866] |

| Difference | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| BGE-M3 - BM25, title + brand + color + bullets | +0.030 [+0.025, +0.036] | +0.048 [+0.040, +0.056] | +0.067 [+0.052, +0.081] |
| Qwen3-Embedding-0.6B - BM25, title + brand + color + bullets | +0.023 [+0.018, +0.028] | +0.038 [+0.030, +0.046] | +0.049 [+0.035, +0.064] |
| OpenAI text-embedding-3-small - BM25, title + brand + color + bullets | +0.036 [+0.030, +0.042] | +0.058 [+0.049, +0.066] | +0.070 [+0.055, +0.084] |
| Qwen3-Embedding-0.6B - BGE-M3 | -0.008 [-0.012, -0.003] | -0.010 [-0.016, -0.004] | -0.017 [-0.030, -0.005] |
| OpenAI text-embedding-3-small - BGE-M3 | +0.006 [+0.001, +0.010] | +0.010 [+0.003, +0.016] | +0.003 [-0.010, +0.015] |
| OpenAI text-embedding-3-small - Qwen3-Embedding-0.6B | +0.013 [+0.009, +0.017] | +0.020 [+0.013, +0.026] | +0.020 [+0.008, +0.033] |
| Hybrid, BM25 + BGE-M3 - BM25, title + brand + color + bullets | +0.019 [+0.016, +0.023] | +0.032 [+0.027, +0.037] | +0.043 [+0.032, +0.054] |
| Hybrid, BM25 + BGE-M3 - BGE-M3 | -0.011 [-0.014, -0.008] | -0.016 [-0.021, -0.012] | -0.024 [-0.034, -0.014] |
| bge-reranker-v2-m3 - BM25, title + brand + color + bullets | +0.046 [+0.041, +0.051] | +0.075 [+0.067, +0.083] | +0.092 [+0.078, +0.106] |
| bge-reranker-v2-m3 - BGE-M3 | +0.016 [+0.011, +0.020] | +0.027 [+0.021, +0.033] | +0.025 [+0.013, +0.037] |
| Qwen3-Reranker-0.6B - BM25, title + brand + color + bullets | +0.042 [+0.036, +0.047] | +0.069 [+0.061, +0.077] | +0.084 [+0.070, +0.098] |
| Qwen3-Reranker-0.6B - BGE-M3 | +0.011 [+0.006, +0.016] | +0.021 [+0.014, +0.028] | +0.017 [+0.004, +0.030] |
| Qwen3-Reranker-0.6B - bge-reranker-v2-m3 | -0.004 [-0.009, -0.000] | -0.006 [-0.012, -0.001] | -0.008 [-0.020, +0.004] |
| bge-reranker-v2-m3, fine-tuned - BGE-M3 | +0.035 [+0.030, +0.040] | +0.061 [+0.053, +0.068] | +0.054 [+0.041, +0.067] |
| bge-reranker-v2-m3, fine-tuned - bge-reranker-v2-m3 | +0.019 [+0.014, +0.023] | +0.033 [+0.027, +0.040] | +0.029 [+0.017, +0.041] |

### The 191 home and kitchen dev queries

| Method | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| Random order | 0.757 [0.734, 0.779] | 0.580 [0.549, 0.610] | 0.612 [0.561, 0.664] |
| BM25, title + brand + color + bullets | 0.821 [0.799, 0.843] | 0.691 [0.661, 0.721] | 0.744 [0.695, 0.793] |
| BGE-M3 | 0.857 [0.836, 0.876] | 0.739 [0.711, 0.768] | 0.809 [0.765, 0.852] |
| Qwen3-Embedding-0.6B | 0.841 [0.820, 0.861] | 0.717 [0.688, 0.745] | 0.794 [0.749, 0.838] |
| OpenAI text-embedding-3-small | 0.856 [0.835, 0.876] | 0.750 [0.720, 0.778] | 0.805 [0.760, 0.848] |
| Hybrid, BM25 + BGE-M3 | 0.843 [0.823, 0.863] | 0.725 [0.697, 0.752] | 0.782 [0.736, 0.826] |
| bge-reranker-v2-m3 | 0.874 [0.855, 0.892] | 0.777 [0.750, 0.803] | 0.847 [0.806, 0.887] |
| Qwen3-Reranker-0.6B | 0.858 [0.838, 0.876] | 0.754 [0.726, 0.779] | 0.807 [0.764, 0.849] |
| bge-reranker-v2-m3, fine-tuned | 0.894 [0.875, 0.912] | 0.816 [0.790, 0.841] | 0.875 [0.839, 0.910] |

| Difference | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| BGE-M3 - BM25, title + brand + color + bullets | +0.036 [+0.018, +0.053] | +0.049 [+0.022, +0.075] | +0.065 [+0.019, +0.111] |
| Qwen3-Embedding-0.6B - BM25, title + brand + color + bullets | +0.020 [+0.003, +0.036] | +0.026 [+0.000, +0.053] | +0.050 [+0.002, +0.098] |
| OpenAI text-embedding-3-small - BM25, title + brand + color + bullets | +0.035 [+0.020, +0.052] | +0.059 [+0.033, +0.086] | +0.061 [+0.015, +0.107] |
| Qwen3-Embedding-0.6B - BGE-M3 | -0.016 [-0.029, -0.003] | -0.022 [-0.042, -0.003] | -0.016 [-0.054, +0.023] |
| OpenAI text-embedding-3-small - BGE-M3 | -0.000 [-0.016, +0.015] | +0.010 [-0.012, +0.033] | -0.005 [-0.046, +0.037] |
| OpenAI text-embedding-3-small - Qwen3-Embedding-0.6B | +0.015 [+0.000, +0.031] | +0.033 [+0.011, +0.055] | +0.011 [-0.031, +0.053] |
| Hybrid, BM25 + BGE-M3 - BM25, title + brand + color + bullets | +0.022 [+0.011, +0.034] | +0.034 [+0.018, +0.050] | +0.038 [-0.001, +0.076] |
| Hybrid, BM25 + BGE-M3 - BGE-M3 | -0.014 [-0.024, -0.004] | -0.015 [-0.029, -0.001] | -0.028 [-0.056, -0.000] |
| bge-reranker-v2-m3 - BM25, title + brand + color + bullets | +0.053 [+0.037, +0.070] | +0.086 [+0.062, +0.112] | +0.103 [+0.055, +0.152] |
| bge-reranker-v2-m3 - BGE-M3 | +0.017 [+0.003, +0.032] | +0.038 [+0.017, +0.058] | +0.037 [-0.000, +0.076] |
| Qwen3-Reranker-0.6B - BM25, title + brand + color + bullets | +0.037 [+0.020, +0.055] | +0.063 [+0.036, +0.090] | +0.063 [+0.012, +0.113] |
| Qwen3-Reranker-0.6B - BGE-M3 | +0.001 [-0.013, +0.016] | +0.014 [-0.007, +0.035] | -0.003 [-0.044, +0.040] |
| Qwen3-Reranker-0.6B - bge-reranker-v2-m3 | -0.016 [-0.029, -0.003] | -0.024 [-0.041, -0.006] | -0.040 [-0.079, -0.002] |
| bge-reranker-v2-m3, fine-tuned - BGE-M3 | +0.037 [+0.021, +0.053] | +0.076 [+0.050, +0.102] | +0.066 [+0.024, +0.109] |
| bge-reranker-v2-m3, fine-tuned - bge-reranker-v2-m3 | +0.020 [+0.004, +0.036] | +0.039 [+0.014, +0.064] | +0.029 [-0.010, +0.067] |

### Queries with "without", nDCG@10

| Method | With "without" (116) | Gain over random | All others (1,973) | Gain over random |
| --- | --- | --- | --- | --- |
| Random order | 0.492 [0.451, 0.534] |  | 0.580 [0.570, 0.589] |  |
| BM25, title + brand + color + bullets | 0.497 [0.451, 0.545] | +0.006 [-0.043, +0.054] | 0.700 [0.691, 0.709] | +0.120 [+0.109, +0.132] |
| BGE-M3 | 0.574 [0.526, 0.621] | +0.082 [+0.038, +0.127] | 0.746 [0.738, 0.755] | +0.167 [+0.156, +0.178] |
| Qwen3-Embedding-0.6B | 0.537 [0.490, 0.585] | +0.046 [+0.000, +0.093] | 0.738 [0.729, 0.747] | +0.158 [+0.148, +0.169] |
| OpenAI text-embedding-3-small | 0.555 [0.512, 0.600] | +0.064 [+0.019, +0.109] | 0.758 [0.749, 0.767] | +0.178 [+0.167, +0.189] |
| Hybrid, BM25 + BGE-M3 | 0.542 [0.497, 0.588] | +0.050 [+0.006, +0.096] | 0.731 [0.722, 0.740] | +0.152 [+0.141, +0.163] |
| bge-reranker-v2-m3 | 0.625 [0.577, 0.673] | +0.133 [+0.088, +0.179] | 0.772 [0.764, 0.781] | +0.193 [+0.182, +0.204] |
| Qwen3-Reranker-0.6B | 0.607 [0.561, 0.650] | +0.115 [+0.070, +0.160] | 0.767 [0.758, 0.775] | +0.187 [+0.176, +0.198] |
| bge-reranker-v2-m3, fine-tuned | 0.733 [0.690, 0.774] | +0.241 [+0.199, +0.282] | 0.801 [0.793, 0.810] | +0.222 [+0.211, +0.233] |

### Time to rerank 50 products for one query

Random dev queries with their 50 best products of hybrid search, one query at a time, after a warm-up, without
network time: 50 queries on the L4, but only 10 on the laptop, because it is so slow. Its 95th percentile
is therefore rough.

| Reranker | Nvidia L4, median | Nvidia L4, 95th percentile | Laptop CPU, median | Laptop CPU, 95th percentile |
| --- | --- | --- | --- | --- |
| bge-reranker-v2-m3 | 0.22 s | 0.24 s | 51.62 s | 52.68 s |
| Qwen3-Reranker-0.6B | 0.92 s | 0.94 s | 101.95 s | 105.72 s |

The fine-tuned model has the same size as bge-reranker-v2-m3, so it was not measured again.

## Searching all US products, `dev`

A rough guide only, and not comparable with the tables above. Most of the 1.2 million products have no grade
for the query and count as misses, even if they fit.

| Method | Recall@10 | Recall@100 |
| --- | --- | --- |
| BM25, title only | 0.220 [0.208, 0.233] | 0.430 [0.415, 0.446] |
| BM25, title + brand + color + bullets | 0.226 [0.213, 0.238] | 0.456 [0.440, 0.471] |
| BGE-M3 | 0.228 [0.216, 0.240] | 0.490 [0.475, 0.505] |
| Hybrid, BM25 + BGE-M3 | 0.271 [0.258, 0.284] | 0.536 [0.520, 0.551] |
| Hybrid, top 50 sorted by bge-reranker-v2-m3 | 0.320 [0.306, 0.333] | 0.536 [0.520, 0.551] |
| Hybrid, top 50 sorted by Qwen3-Reranker-0.6B | 0.310 [0.297, 0.323] | 0.536 [0.520, 0.551] |
| Hybrid, top 50 sorted by bge-reranker-v2-m3, fine-tuned | 0.312 [0.298, 0.325] | 0.536 [0.520, 0.551] |
| Highest possible | 0.901 | 1.000 |

| Difference | Recall@10 | Recall@100 |
| --- | --- | --- |
| BGE-M3 - BM25, title + brand + color + bullets | +0.003 [-0.009, +0.014] | +0.035 [+0.022, +0.048] |
| Hybrid, BM25 + BGE-M3 - BGE-M3 | +0.043 [+0.035, +0.051] | +0.045 [+0.037, +0.054] |
| bge-reranker-v2-m3 - Hybrid, BM25 + BGE-M3 | +0.049 [+0.042, +0.056] | +0.000 [+0.000, +0.000] |
| Qwen3-Reranker-0.6B - Hybrid, BM25 + BGE-M3 | +0.039 [+0.031, +0.047] | +0.000 [+0.000, +0.000] |
| Qwen3-Reranker-0.6B - bge-reranker-v2-m3 | -0.010 [-0.017, -0.003] | +0.000 [+0.000, +0.000] |
| bge-reranker-v2-m3, fine-tuned - bge-reranker-v2-m3 | -0.008 [-0.015, -0.002] | +0.000 [+0.000, +0.000] |

A reranker only changes the order inside the top 50, so it cannot change Recall@100. Its Recall@10 cannot be higher
than 0.449, which a perfect order of these 50 products would reach.

### Grades of the first ten results

Products without a grade count as misses in the recall, so a method that puts more of them first gets a lower recall,
whether they fit the query or not.

| Share of the top 10 | Exact | Substitute | Complement | Irrelevant | No grade |
| --- | --- | --- | --- | --- | --- |
| Hybrid, BM25 + BGE-M3 | 17.9% | 6.7% | 1.3% | 2.0% | 72.1% |
| Hybrid, top 50 sorted by bge-reranker-v2-m3 | 21.7% | 7.2% | 1.6% | 2.0% | 67.5% |
| Hybrid, top 50 sorted by Qwen3-Reranker-0.6B | 20.9% | 7.6% | 1.5% | 1.9% | 68.1% |
| Hybrid, top 50 sorted by bge-reranker-v2-m3, fine-tuned | 21.6% | 5.5% | 0.8% | 1.4% | 70.7% |

### Do BM25 and the embeddings find the same products?

The Exact products of all dev queries, by which method has them in its top 100. BM25 searches title, brand, color
and bullets.

| Found in the top 100 by | Exact products | Share |
| --- | --- | --- |
| Both | 5,837 | 31.8% |
| Only BM25 | 1,909 | 10.4% |
| Only BGE-M3 | 2,565 | 14.0% |
| Neither | 8,050 | 43.8% |

Both top 100s together, up to 200 products per query, have a recall of 0.596 [0.581, 0.611]. A hybrid
of these two lists cannot find more.

### Hybrid search, eight settings

Weighted reciprocal rank fusion with the formula of Qdrant and a BM25 weight of 1. nDCG is measured on the graded
products, recall on all US products. The setting with the highest nDCG is chosen. The best of eight looks slightly
too good on the queries it was chosen on.

| Method | nDCG | nDCG@10 | Recall@10 | Recall@100 |
| --- | --- | --- | --- | --- |
| Hybrid, k 10, BGE-M3 weight 1 (chosen) | 0.834 | 0.721 | 0.271 | 0.536 |
| Hybrid, k 10, BGE-M3 weight 2 | 0.830 | 0.716 | 0.269 | 0.538 |
| Hybrid, k 10, BGE-M3 weight 3 | 0.827 | 0.713 | 0.269 | 0.535 |
| Hybrid, k 10, BGE-M3 weight 5 | 0.824 | 0.708 | 0.266 | 0.528 |
| Hybrid, k 60, BGE-M3 weight 1 | 0.834 | 0.721 | 0.262 | 0.536 |
| Hybrid, k 60, BGE-M3 weight 2 | 0.828 | 0.712 | 0.256 | 0.538 |
| Hybrid, k 60, BGE-M3 weight 3 | 0.825 | 0.706 | 0.252 | 0.535 |
| Hybrid, k 60, BGE-M3 weight 5 | 0.821 | 0.701 | 0.248 | 0.528 |
| BM25 alone | 0.815 | 0.689 | 0.226 | 0.456 |
| BGE-M3 alone | 0.845 | 0.737 | 0.228 | 0.490 |

On the graded products, both methods rank the same list. There, a higher weight in this formula makes the order of
BGE-M3 count less, not more, because its scores fall more slowly from rank to rank.

## Approximate search in Qdrant, `dev`

Qdrant does not compare a query with every product. It follows a graph, and `hnsw_ef` sets how many candidates it
keeps on the way. The table shows how many of the exact ten best products of BGE-M3 it finds among
1,215,854 products, and the time per search on a laptop, one search at a time, without the embedding of
the query. The smallest value that finds at least 95% is chosen.

| hnsw_ef | Share of the exact top 10 | Median | 95th percentile |
| --- | --- | --- | --- |
| 64 | 87.6% | 3.8 ms | 4.9 ms |
| 128 | 92.6% | 4.5 ms | 6.5 ms |
| 256 (chosen) | 95.8% | 5.7 ms | 10.4 ms |

Hybrid search in Qdrant with this value has a Recall@10 of 0.270 and a Recall@100 of
0.536, with a median of 11.0 ms and a 95th percentile of 13.7 ms
for 100 products.

## German home and kitchen queries, `dev`

Machine-translated queries, not checked by a person. `gpt-6-luna` translated English queries of ESCI into German,
and the products and grades stayed the same. A second call translated the German query back to English.

- A lower score can come from a bad translation as well as from the search.
- Translating back has an unfair advantage: the German text came from English.
- The translation also corrects some spelling mistakes of the English queries, which can help the German scores.

| Queries | Translated | Failed the check at first | Dropped | Kept | Identical to the English query |
| --- | --- | --- | --- | --- | --- |
| `dev` | 190 | 0 | 0 | 190 | 7 |
| `test` | 300 | 1 | 0 | 300 | 9 |

A translation fails if it is empty, lacks a number of the English query or is far too long. It is then tried once more,
and dropped if it fails again.

### The graded products of the 190 German dev queries

| Method, nDCG | German | Translated back to English | The same queries in English | German - English |
| --- | --- | --- | --- | --- |
| BM25, title + brand + color + bullets | 0.782 [0.758, 0.804] | 0.829 [0.807, 0.850] | 0.822 [0.800, 0.843] | -0.040 [-0.060, -0.020] |
| BGE-M3 | 0.835 [0.813, 0.857] | 0.851 [0.830, 0.871] | 0.856 [0.835, 0.875] | -0.021 [-0.037, -0.005] |
| Hybrid, BM25 + BGE-M3 | 0.831 [0.809, 0.853] | 0.846 [0.824, 0.866] | 0.843 [0.823, 0.863] | -0.012 [-0.027, +0.004] |
| bge-reranker-v2-m3 | 0.845 [0.824, 0.865] | 0.865 [0.845, 0.884] | 0.874 [0.855, 0.892] | -0.029 [-0.044, -0.014] |
| bge-reranker-v2-m3, fine-tuned | 0.855 [0.835, 0.874] | 0.890 [0.871, 0.908] | 0.893 [0.874, 0.911] | -0.038 [-0.055, -0.022] |

| Method, nDCG@10 | German | Translated back to English | The same queries in English | German - English |
| --- | --- | --- | --- | --- |
| BM25, title + brand + color + bullets | 0.624 [0.592, 0.655] | 0.701 [0.670, 0.731] | 0.690 [0.661, 0.719] | -0.066 [-0.099, -0.033] |
| BGE-M3 | 0.716 [0.686, 0.746] | 0.729 [0.699, 0.758] | 0.738 [0.709, 0.767] | -0.022 [-0.047, +0.003] |
| Hybrid, BM25 + BGE-M3 | 0.712 [0.682, 0.742] | 0.726 [0.695, 0.754] | 0.724 [0.696, 0.750] | -0.011 [-0.036, +0.012] |
| bge-reranker-v2-m3 | 0.732 [0.703, 0.760] | 0.762 [0.733, 0.790] | 0.777 [0.750, 0.803] | -0.045 [-0.068, -0.023] |
| bge-reranker-v2-m3, fine-tuned | 0.745 [0.715, 0.773] | 0.811 [0.783, 0.837] | 0.815 [0.788, 0.840] | -0.070 [-0.096, -0.046] |

| Difference, German queries | nDCG | nDCG@10 | MRR |
| --- | --- | --- | --- |
| BGE-M3 - BM25, title + brand + color + bullets | +0.053 [+0.034, +0.073] | +0.092 [+0.060, +0.125] | +0.103 [+0.049, +0.157] |
| Hybrid, BM25 + BGE-M3 - BGE-M3 | -0.004 [-0.012, +0.004] | -0.004 [-0.016, +0.008] | +0.000 [-0.023, +0.024] |
| bge-reranker-v2-m3 - BGE-M3 | +0.010 [-0.004, +0.023] | +0.016 [-0.006, +0.037] | +0.037 [-0.005, +0.079] |
| bge-reranker-v2-m3, fine-tuned - BGE-M3 | +0.020 [+0.003, +0.037] | +0.028 [+0.001, +0.056] | +0.030 [-0.015, +0.076] |
| bge-reranker-v2-m3, fine-tuned - bge-reranker-v2-m3 | +0.010 [-0.006, +0.026] | +0.012 [-0.013, +0.038] | -0.007 [-0.050, +0.037] |
| BM25, title + brand + color + bullets: translated back - German | +0.047 [+0.028, +0.066] | +0.077 [+0.046, +0.110] | +0.091 [+0.037, +0.147] |
| BGE-M3: translated back - German | +0.016 [+0.001, +0.032] | +0.012 [-0.011, +0.037] | +0.038 [-0.003, +0.080] |
| Hybrid, BM25 + BGE-M3: translated back - German | +0.015 [-0.002, +0.032] | +0.013 [-0.012, +0.039] | +0.032 [-0.012, +0.077] |
| bge-reranker-v2-m3: translated back - German | +0.020 [+0.006, +0.033] | +0.030 [+0.009, +0.051] | +0.024 [-0.011, +0.059] |
| bge-reranker-v2-m3, fine-tuned: translated back - German | +0.035 [+0.018, +0.051] | +0.066 [+0.041, +0.091] | +0.063 [+0.021, +0.105] |

### All US products, German queries

The same rough guide as above: products without a grade count as misses.

| Method | Recall@10, German | Recall@10, back | Recall@10, English | Recall@100, German | Recall@100, back | Recall@100, English |
| --- | --- | --- | --- | --- | --- | --- |
| BM25, title + brand + color + bullets | 0.053 | 0.192 | 0.202 | 0.137 | 0.453 | 0.447 |
| BGE-M3 | 0.120 | 0.209 | 0.227 | 0.330 | 0.495 | 0.497 |
| Hybrid, BM25 + BGE-M3 | 0.108 | 0.236 | 0.261 | 0.312 | 0.521 | 0.524 |
| Hybrid, top 50 sorted by bge-reranker-v2-m3 | 0.169 | 0.291 | 0.309 | 0.312 | 0.521 | 0.524 |
| BGE-M3, top 50 sorted by bge-reranker-v2-m3 | 0.158 | 0.276 |  | 0.330 | 0.495 |  |
| Hybrid, top 50 sorted by bge-reranker-v2-m3, fine-tuned | 0.159 | 0.288 | 0.302 | 0.312 | 0.521 | 0.524 |
| BGE-M3, top 50 sorted by bge-reranker-v2-m3, fine-tuned | 0.156 | 0.278 |  | 0.330 | 0.495 |  |

| Difference, German queries | Recall@10 | Recall@100 |
| --- | --- | --- |
| Hybrid, BM25 + BGE-M3 - BGE-M3 | -0.012 [-0.028, +0.006] | -0.018 [-0.041, +0.005] |
| BGE-M3, top 50 sorted by bge-reranker-v2-m3, fine-tuned - Hybrid, top 50 sorted by bge-reranker-v2-m3, fine-tuned | -0.003 [-0.021, +0.012] | +0.018 [-0.005, +0.041] |
| BGE-M3, top 50 sorted by bge-reranker-v2-m3 - Hybrid, top 50 sorted by bge-reranker-v2-m3 | -0.011 [-0.026, +0.002] | +0.018 [-0.005, +0.041] |

### The setup for German

**Translate the query to English, then search as in English:** hybrid search, with the top 50 sorted by the fine-tuned
reranker. The best setup without translation is BGE-M3 alone, sorted by the same reranker. The rules were fixed before
the first German score: the candidates with the higher Recall@100, the reranker with the higher nDCG, and translation
only if it is clearly better. The table shows the gain from translating:

| Queries | Number | nDCG | nDCG@10 | Recall@10 | Recall@100 |
| --- | --- | --- | --- | --- | --- |
| All | 190 | +0.035 [+0.018, +0.051] | +0.066 [+0.041, +0.091] | +0.132 [+0.098, +0.167] | +0.190 [+0.145, +0.236] |
| Not the same as the original after translating back | 142 | +0.039 [+0.018, +0.060] | +0.072 [+0.041, +0.103] | +0.118 [+0.081, +0.158] | +0.185 [+0.135, +0.236] |

The gain does not only come from queries that return to exactly the same words. It may still be smaller for questions
that were written in German. Translating needs a paid call for every search, and its time was not measured.

<!-- end of tables -->

## Where BM25 fails

These are the 20 `dev` queries with the lowest nDCG@10 for BM25 on title, brand, color and bullets. The
examples are invented, because the real queries are part of the dataset. Some queries fit more than one group,
and each is counted once.

| Kind of failure | Queries | What happens |
| --- | --- | --- |
| Other words for the same thing | 5 | A search for a "kids" item misses products that only state a child's size, and "hoodie" misses "hooded sweatshirt". |
| "Without" | 4 | BM25 looks for the word that should be absent. A search for "mug without handle" puts mugs that mention a handle first. |
| Misspelled words | 4 | A misspelled word matches nothing, so only the least useful words of the query count. |
| Very short query or doubtful grade | 4 | The query has several meanings, or the only products graded Exact have no clear link to it. |
| Accessory or related product first | 2 | A search for a device puts its cases first, because they repeat the name of the device more often. |
| Another way to write a size | 1 | "30x60" does not match "30 in. x 60 in." |

Two limits of this list:

- Eight of the 20 queries have only one Exact product, so a single misplaced product gives a very low score.
- Some grades look wrong. For a few "without" queries, products that do have the unwanted feature are graded
  Exact. A better method can therefore gain less on these queries than one would expect.

Semantic search in Phase 2 should help most with other words, and probably with misspellings. "Without" may stay
hard, because embeddings also place "with" and "without" close together. The `dev` table above shows that the
embedding models do help on "without" queries, but these stay much harder than the others.
