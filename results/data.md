# Demo catalogue in numbers

Written by `uv run pipeline/catalogue.py`. The data is Amazon Reviews 2023, categories Home and Kitchen and
Appliances, joined with the US products of Amazon ESCI.

## Products after each filter

| Filter | Products |
| --- | --- |
| US products in ESCI | 1,215,854 |
| in Home and Kitchen or Appliances | 57,922 |
| with a usable price | 26,497 |
| with at least 1 usable review | 26,104 |
| with at least 5 usable reviews | 21,955 |
| in the catalogue (at most 20,000, seed 0) | 20,000 |

## Reviews after each filter

A review has enough text if at least 40 characters remain after removing HTML and video markers.

| Filter | Reviews |
| --- | --- |
| reviews read | 69,538,549 |
| for a product with a price | 4,401,718 |
| with enough text | 3,413,369 |
| without repeated texts | 3,380,880 |
| kept, at most 20 per product | 387,932 |
| in the catalogue | 344,866 |

The sections below describe the 20,000 products and 344,866 reviews of the catalogue.

## Price

| 5th percentile | Median | 95th percentile |
| --- | --- | --- |
| $7.85 | $22.48 | $233.70 |

## Reviews per product

| Mean | Median | Lowest | Highest | Products with 20 |
| --- | --- | --- | --- | --- |
| 17.2 | 20 | 5 | 20 | 69.9% |

## Star ratings of the kept reviews

| Stars | Reviews | Share |
| --- | --- | --- |
| 5 | 206,652 | 59.9% |
| 4 | 39,256 | 11.4% |
| 3 | 26,674 | 7.7% |
| 2 | 18,882 | 5.5% |
| 1 | 53,402 | 15.5% |

## The kept reviews are not a neutral sample

At most 20 reviews per product are kept, those with the most helpful votes first and then the newest. The table
shows the average rating per product, averaged over the products.

| Ratings | Average |
| --- | --- |
| Amazon's `average_rating` (all ratings, also without text) | 4.46 |
| All usable reviews | 4.14 |
| Kept reviews | 3.97 |

The kept reviews differ from `average_rating` by -0.49 stars on average, and are lower for 77% of the
products. Of this difference, -0.32 is already there in all usable reviews, before choosing, and -0.16 comes
from choosing the most helpful and newest ones. Use `average_rating` for a product's rating, and the reviews only for what people say about it.

## Ten largest subcategories

The second level of Amazon's category path. 705 products have none.

| Subcategory | Products | Share |
| --- | --- | --- |
| Kitchen & Dining | 8,291 | 41.5% |
| Home Décor Products | 3,648 | 18.2% |
| Furniture | 1,278 | 6.4% |
| Event & Party Supplies | 1,103 | 5.5% |
| Storage & Organization | 693 | 3.5% |
| Parts & Accessories | 688 | 3.4% |
| Heating, Cooling & Air Quality | 658 | 3.3% |
| Bedding | 527 | 2.6% |
| Seasonal Décor | 520 | 2.6% |
| Bath | 484 | 2.4% |
