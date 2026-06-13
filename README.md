# Idea Data Scraper

Reusable multi-dataset pipeline for turning noisy source data into clustered "idea" maps.

It keeps the same high-level flow as the original `ppbSubreddit` project:

1. Collect source records into a normalized format.
2. Distill each record into structured insight units with Bedrock.
3. Embed and cluster near-duplicate insights.
4. Export 2D node data for a separate mindmap UI.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The scaffold defaults to Claude Opus 4.5 for distillation. You can override it at any time by changing `BEDROCK_MODEL_ID` in `.env`.

## Output layout

Every dataset gets its own folder under `data/<dataset-slug>/`.

Example:

```text
data/passportbros/
  manifest.json
  index.json
  raw_records.jsonl
  raw_records.json
  record_embeddings.npz
  record_clusters.json
  record_cluster_representatives.json
  insights.jsonl
  embeddings.npz
  clustered_insights.json
  mindmap.json
```

## Example: Reddit dataset

Build the index:

```bash
python -m idea_data_scraper index reddit \
  --dataset passportbros \
  --subreddit thepassportbros
```

Screen the indexed candidates before fetching full threads:

```bash
python -m idea_data_scraper screen \
  --dataset passportbros \
  --niche "Travel-arbitrage, geoarbitrage, dating-market, and expat-lifestyle ideas that fit the project."
```

That writes resumable screening results to `screenings.jsonl` and a review-friendly merged
`screened_index.json`. Once a dataset has been screened, you can fetch only the high-fit items:

```bash
python -m idea_data_scraper fetch \
  --dataset passportbros \
  --budget-seconds 60 \
  --min-fit-score 4
```

Or materialize a broader ideation keep set that includes all `4-5` items plus a chosen fraction of
the `3` bucket:

```bash
python -m idea_data_scraper select-ideation \
  --dataset passportbros \
  --adjacent-fraction 0.5

python -m idea_data_scraper fetch \
  --dataset passportbros \
  --budget-seconds 60 \
  --use-ideation-selection
```

Fetch full records in resumable chunks:

```bash
python -m idea_data_scraper fetch \
  --dataset passportbros \
  --budget-seconds 60
```

Finalize the raw dataset:

```bash
python -m idea_data_scraper finalize --dataset passportbros
```

Validate the prompt on a small sample:

```bash
python -m idea_data_scraper distill \
  --dataset passportbros \
  --sample 5 \
  --dataset-description "Reddit threads and comments from r/thepassportbros" \
  --voice-context "Preserve the edge when it is actually present, but do not invent facts."
```

Run the rest of the pipeline:

```bash
python -m idea_data_scraper embed --dataset passportbros --concurrency 16
python -m idea_data_scraper cluster --dataset passportbros --threshold 0.20
python -m idea_data_scraper mindmap --dataset passportbros
```

Check progress at any time:

```bash
python -m idea_data_scraper status --dataset passportbros
```

## Example: Twitter account dataset

Index the top tweets from a recent account timeline:

```bash
python -m idea_data_scraper index twitter_account \
  --dataset levelsio-top120 \
  --username levelsio \
  --scan-limit 500 \
  --max-items 120 \
  --max-supporting-replies 3
```

That scans the most recent 500 timeline tweets, ranks them locally by engagement,
keeps the top 120, and stores up to 3 top audience replies per selected tweet.

Then run the same downstream stages:

```bash
python -m idea_data_scraper fetch --dataset levelsio-top120 --budget-seconds 120
python -m idea_data_scraper finalize --dataset levelsio-top120
python -m idea_data_scraper distill --dataset levelsio-top120 --sample 5
python -m idea_data_scraper embed --dataset levelsio-top120 --concurrency 16
python -m idea_data_scraper cluster --dataset levelsio-top120 --threshold 0.35
python -m idea_data_scraper mindmap --dataset levelsio-top120
```

## Example: 4plebs archive dataset

Index the newest archived `/trv/` threads from 4plebs:

```bash
python -m idea_data_scraper index fourplebs_archive \
  --dataset trv-newest1000 \
  --board trv \
  --max-items 1000 \
  --max-supporting-posts 100
```

That walks the newest archived OP threads on the selected board and stores a resumable index.
Because the archive search endpoint effectively tops out around 1,000 results per query, this
source currently focuses on "newest N" runs up to 1,000 items. Larger backfills can be added
later with date-window batching.

Then run the same downstream stages:

```bash
python -m idea_data_scraper fetch --dataset trv-newest1000 --budget-seconds 600
python -m idea_data_scraper finalize --dataset trv-newest1000
python -m idea_data_scraper distill --dataset trv-newest1000 --sample 50
```

For archive-heavy sources like `/trv/`, screening the index first is a good way to avoid paying to
fetch and distill threads that are nowhere near your niche:

```bash
python -m idea_data_scraper screen \
  --dataset trv-newest1000 \
  --niche "Digital nomad, expat, geoarbitrage, cheap-travel, remote-work, and location-strategy ideas." \
  --sample 100
```

After screening, you can materialize the ideation shortlist and fetch only that subset:

```bash
python -m idea_data_scraper select-ideation \
  --dataset trv-newest1000 \
  --adjacent-fraction 0.5

python -m idea_data_scraper fetch \
  --dataset trv-newest1000 \
  --budget-seconds 600 \
  --use-ideation-selection
```

## Cheaper large-scale path

When you want to explore a much larger fetched corpus without paying to distill every raw record, you
can cluster the raw records first and distill only one representative record per cluster.

On a fresh dataset (or a copied dataset if you want to preserve an older full-distill run):

```bash
python -m idea_data_scraper embed-records --dataset trv-strong323 --concurrency 16
python -m idea_data_scraper cluster-records --dataset trv-strong323 --target-clusters 180
python -m idea_data_scraper distill --dataset trv-strong323 --use-record-cluster-selection
```

`cluster-records` writes `record_cluster_representatives.json`, which is just a normal selection file.
So you can also swap in your own `.txt` or `.json` selection file with `distill --selection-file ...`.

If you prefer threshold-based raw clustering instead of a fixed representative count, use:

```bash
python -m idea_data_scraper cluster-records --dataset trv-strong323 --threshold 0.32
```

## Adding a new scraper

List built-in sources:

```bash
python -m idea_data_scraper list-sources
```

Scaffold a new source adapter:

```bash
python -m idea_data_scraper scaffold-source hacker_news
```

That creates `idea_data_scraper/sources/hacker_news.py`.

Each source only needs to implement two methods:

- `build_index()`: return lightweight normalized records for discovery/ranking.
- `fetch_record(meta)`: return the full normalized record, including `supporting_texts`.

Normalized record shape:

```json
{
  "id": "unique-id",
  "title": "Headline or title",
  "body": "Main text body",
  "score": 123,
  "url": "https://example.com/item",
  "created_utc": 1717000000,
  "created_date": "2024-05-29",
  "support_count": 42,
  "supporting_texts": [
    {
      "id": "reply-1",
      "body": "Supporting text, reply, review, or comment",
      "score": 55,
      "parent_id": "root-id",
      "created_utc": 1717000100
    }
  ]
}
```

## Notes

- The Bedrock calls use `AWS_BEARER_TOKEN_BEDROCK`.
- The default distillation model is whatever `BEDROCK_MODEL_ID` points to in `.env`. The example file is set to Claude Opus 4.5.
- The `twitter_account` source uses `TWITTER_API_IO` for authentication.
- The default distillation prompt is dataset-agnostic, but you can override `dataset-description`, `voice-context`, `output-goal`, and item/supporting labels per dataset. Those settings are persisted in `manifest.json`.
- For large corpora, `embed-records` + `cluster-records` lets you spend Titan embedding pennies on the whole raw corpus, then reserve Claude distillation for only the representative records.
- This repo only creates the data artifacts. It does not include the web UI that renders the mindmap.
