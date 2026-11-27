# Data Card: IMDb Movie Reviews (as used in SentimentAI-PyTorch)

## Source and provenance
- **Dataset:** IMDb Large Movie Review Dataset, Maas et al., "Learning Word Vectors for Sentiment Analysis", ACL 2011.
- **Primary loader:** Hugging Face `stanfordnlp/imdb` (official 25,000 train / 25,000 test split).
- **Fallback used for the executed notebook:** a CSV copy of the 50,000 labelled reviews from `https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv` (Hugging Face was not reachable in the environment where the notebook was executed). I did not verify this copy's own provenance beyond its matching the 50,000-review, balanced structure; it has **no official split**.

## Composition (measured in the executed notebook)
- 50,000 reviews, columns `review` (text with HTML such as `<br />`) and `sentiment` (positive/negative), 25,000 per class, no missing values, no empty reviews.
- 423 duplicate reviews (after cleaning) were removed, leaving 49,577.
- Final splits: train 39,661 / validation 4,958 / test 4,958 (stratified, seed 42; about 50.2% positive in each).
- Cross-split duplicate check: 0 overlaps between train, validation and test.

## Intended use
Educational sentiment-classification experiments (internship Task 05).

## Preprocessing
HTML removal, entity decoding, ASCII normalisation, lowercasing, URL removal, contraction expansion (`wasn't` -> `was not`), punctuation clean-up keeping `!` and `?`, whitespace normalisation. No stop-word removal or stemming (negations are kept).

## Data splitting
- With the official split (Hugging Face mode): official test kept untouched; 10% of train becomes validation; training reviews that also appear in test are dropped.
- Without it (CSV mode, used here): stratified 80/10/10 split. Because this is not the official test set, results are **not directly comparable** with published IMDb benchmarks.

## Licensing and usage restrictions
Not verified by me. Check the dataset's original page and the Hugging Face dataset card before any use beyond coursework, and do not assume the CSV mirror carries any particular license.

## Potential biases and limitations
- Reviewers are self-selected IMDb users, not a representative population; language is English only.
- Reviews are polarised (extreme ratings only), so neutral opinions are absent.
- Topics, genres and eras are skewed toward what IMDb users reviewed; names of films, actors and directors can leak sentiment.

## Privacy
Reviews are public user-written text that can contain names or personal opinions. No attempt was made to anonymise them. Do not use the data to profile individuals.
