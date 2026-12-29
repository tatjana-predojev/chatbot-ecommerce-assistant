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

## Queries with "without", nDCG@10 on `dev`

| Queries | Number | Random order | BM25, title + brand + color + bullets | Difference |
| --- | --- | --- | --- | --- |
| With the word "without" | 116 | 0.492 [0.451, 0.534] | 0.497 [0.451, 0.545] | +0.006 [-0.043, +0.054] |
| All others | 1,973 | 0.580 [0.570, 0.589] | 0.700 [0.691, 0.709] | +0.120 [+0.109, +0.132] |

## Searching all US products, `dev`

A rough guide only, and not comparable with the tables above. Most of the 1.2 million products have no grade
for the query and count as misses, even if they fit.

| Method | Recall@10 | Recall@100 |
| --- | --- | --- |
| BM25, title only | 0.220 [0.208, 0.233] | 0.430 [0.415, 0.446] |
| BM25, title + brand + color + bullets | 0.226 [0.213, 0.238] | 0.456 [0.440, 0.471] |
| Highest possible | 0.901 | 1.000 |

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
hard, because embeddings also place "with" and "without" close together. The table above will show it.
