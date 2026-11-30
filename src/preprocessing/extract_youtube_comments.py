
"""
extract_youtube_comments.py
-----------------------------
Independent implementation (climate-stance-indic-nlp project), Phase 3
Stage 3 (the real-test-data stage of the locked-in dataset plan).

Pulls real Hindi/Bengali YouTube comments from climate-change/global-
warming related videos, using the free YouTube Data API v3. This is the
ONLY genuinely native (non-translated) text in the whole project -- used
later as the test set, after 3-LLM-agreement labeling (per the
instructor's explicit methodology: label with ChatGPT, Claude, and
Gemini independently; keep only comments where all three agree; discard
the rest).

This script does NOT label anything -- it only collects raw comments and
prepares them for the manual batch-labeling workflow (since the user
has web-chat access to the LLMs, not API keys for all three).

METHOD:
- Search YouTube for a curated list of Hindi- and Bengali-language
  queries about climate change / global warming.
- Pull top-level comments from the resulting videos (not replies, to
  keep each comment reasonably self-contained/interpretable without
  needing thread context).
- Filter out comments that are almost certainly not Hindi or Bengali at
  all (very rough script-presence heuristic -- NOT a claim of accurate
  language identification, just a cheap way to drop obviously
  irrelevant junk before the labeling step, which is the part that
  actually needs to be precise).
- Deduplicate.
- Cap at a target count (default 600, per the instructor's "500 to 600
  comments" guidance) with a roughly balanced split between queries, so
  one single viral video doesn't dominate the whole sample.

Usage:
    python3 extract_youtube_comments.py --api_key YOUR_KEY --target_count 600

Writes:
    data/raw/youtube_comments_raw.csv (all columns: video_id, video_title,
        comment_id, text, like_count, published_at)
    data/processed/youtube_comments_for_labeling_batches/batch_XX.txt
        (numbered, human-pasteable batches for the manual LLM labeling
        workflow)
"""

import argparse
import csv
import os
import re
import time

import requests

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RAW_OUT_PATH = os.path.join(ROOT_DIR, "data", "raw", "youtube_comments_raw.csv")
BATCH_OUT_DIR = os.path.join(ROOT_DIR, "data", "processed", "youtube_comments_for_labeling_batches")

# Curated search queries -- mix of native-script and common
# romanized/English-mixed phrasing, since real comments often code-mix.
SEARCH_QUERIES = [
    "जलवायु परिवर्तन न्यूज़",
    "ग्लोबल वार्मिंग हिंदी",
    "जलवायु परिवर्तन असर भारत",
    "জলবায়ু পরিবর্তন বাংলা",
    "গ্লোবাল ওয়ার্মিং বাংলাদেশ",
    "বাংলাদেশ জলবায়ু পরিবর্তন প্রভাব",
    "climate change Hindi news",
    "global warming Bengali news",
    # Additional queries added after the first extraction pass returned
    # only 119 comments (well short of the 500-600 target) -- broader
    # and more varied phrasing to surface more distinct videos.
    "ग्लोबल वार्मिंग समाचार",
    "जलवायु परिवर्तन डिबेट",
    "climate change denial India",
    "ग्लोबल वार्मिंग सच या झूठ",
    "জলবায়ু পরিবর্তন নিয়ে বিতর্ক",
    "গ্লোবাল ওয়ার্মিং সত্যি না মিথ্যা",
    "ভারত জলবায়ু পরিবর্তন",
    "climate change effects India Hindi",
    "বাংলাদেশ আবহাওয়া পরিবর্তন",
    "जलवायु संकट भारत",
    "পরিবেশ দূষণ জলবায়ু",
    "global warming reality Hindi",
    "জলবায়ু পরিবর্তন ভিডিও",
    "ग्लोबल वार्मिंग प्रभाव भारत",
    "আবহাওয়া পরিবর্তন সংকট",
]

# Very rough Unicode-range presence check -- NOT a claim of accurate
# language identification (that is explicitly out of scope for this
# quick filter). Just drops comments with zero Devanagari/Bengali
# characters at all, which are almost certainly pure-English/irrelevant
# junk, before the labeling step.
def has_indic_script(text: str) -> bool:
    for ch in text:
        if '\u0900' <= ch <= '\u097F' or '\u0980' <= ch <= '\u09FF':
            return True
    return False


def search_videos(api_key, query, max_results=5):
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "part": "snippet", "q": query, "type": "video",
        "maxResults": max_results, "relevanceLanguage": "hi",
        "key": api_key,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [
        {"video_id": item["id"]["videoId"], "video_title": item["snippet"]["title"], "query": query}
        for item in data.get("items", [])
    ]


def fetch_comments(api_key, video_id, max_comments=100):
    comments = []
    url = "https://www.googleapis.com/youtube/v3/commentThreads"
    page_token = None
    while len(comments) < max_comments:
        params = {
            "part": "snippet", "videoId": video_id, "maxResults": 100,
            "textFormat": "plainText", "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code == 403:
            # Comments disabled on this video -- not an error in our
            # pipeline, just skip it.
            print(f"  Comments disabled or forbidden for video {video_id}, skipping.")
            return comments
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "comment_id": item["snippet"]["topLevelComment"]["id"],
                "text": top["textDisplay"],
                "like_count": top.get("likeCount", 0),
                "published_at": top.get("publishedAt", ""),
            })
            if len(comments) >= max_comments:
                break
        page_token = data.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.2)  # be polite to the API, avoid hammering it
    return comments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_key", required=True)
    ap.add_argument("--target_count", type=int, default=600)
    ap.add_argument("--videos_per_query", type=int, default=10)
    ap.add_argument("--comments_per_video", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=25,
                     help="Comments per manual-labeling batch file")
    ap.add_argument("--resume", action="store_true",
                     help="Load any existing youtube_comments_raw.csv first and "
                          "add newly found comments on top of it, instead of "
                          "starting over from zero and losing a previous "
                          "partial run's results.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(RAW_OUT_PATH), exist_ok=True)
    os.makedirs(BATCH_OUT_DIR, exist_ok=True)

    all_rows = []
    seen_texts = set()

    if args.resume and os.path.exists(RAW_OUT_PATH):
        import csv as _csv
        with open(RAW_OUT_PATH, "r", encoding="utf-8-sig") as f:
            existing = list(_csv.DictReader(f))
        all_rows.extend(existing)
        seen_texts.update(row["text"] for row in existing)
        print(f"Resumed with {len(all_rows)} comments already collected from a previous run.")

    for query in SEARCH_QUERIES:
        print(f"\nSearching: {query}")
        try:
            videos = search_videos(args.api_key, query, max_results=args.videos_per_query)
        except requests.exceptions.HTTPError as e:
            print(f"  Search failed for '{query}': {e}")
            continue

        for video in videos:
            print(f"  Video: {video['video_title'][:60]}...")
            try:
                comments = fetch_comments(args.api_key, video["video_id"], max_comments=args.comments_per_video)
            except requests.exceptions.HTTPError as e:
                print(f"    Fetch failed: {e}")
                continue

            for c in comments:
                text = re.sub(r"\s+", " ", c["text"]).strip()
                if not text or text in seen_texts:
                    continue
                if not has_indic_script(text):
                    continue
                seen_texts.add(text)
                all_rows.append({
                    "video_id": video["video_id"],
                    "video_title": video["video_title"],
                    "search_query": query,
                    "comment_id": c["comment_id"],
                    "text": text,
                    "like_count": c["like_count"],
                    "published_at": c["published_at"],
                })
            print(f"    +{len(comments)} comments fetched, running total unique: {len(all_rows)}")

            if len(all_rows) >= args.target_count:
                break
        if len(all_rows) >= args.target_count:
            break

    all_rows = all_rows[: args.target_count]
    print(f"\nTotal unique Indic-script comments collected: {len(all_rows)}")

    with open(RAW_OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()) if all_rows else [
            "video_id", "video_title", "search_query", "comment_id", "text", "like_count", "published_at"
        ])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved raw comments -> {RAW_OUT_PATH}")

    # Write numbered, human-pasteable batches for the manual 3-LLM
    # labeling workflow (ChatGPT / Claude / Gemini web chat).
    n_batches = (len(all_rows) + args.batch_size - 1) // args.batch_size
    for b in range(n_batches):
        batch_rows = all_rows[b * args.batch_size : (b + 1) * args.batch_size]
        batch_path = os.path.join(BATCH_OUT_DIR, f"batch_{b+1:02d}.txt")
        with open(batch_path, "w", encoding="utf-8") as f:
            f.write(
                "Classify the stance of EACH numbered comment below toward this claim:\n"
                '"Climate change and global warming is a serious concern."\n\n'
                "For each comment, respond with its number followed by exactly one label: "
                "Favour, Against, or None.\n"
                "Favour = agrees the claim is a serious concern.\n"
                "Against = disagrees with the claim.\n"
                "None = neutral, unrelated, or no clear stance.\n\n"
                "Comments:\n"
            )
            for i, row in enumerate(batch_rows, start=1):
                f.write(f"{i}. {row['text']}\n")
        print(f"  Wrote {batch_path} ({len(batch_rows)} comments)")

    print(f"\n{n_batches} batch files written to {BATCH_OUT_DIR}")
    print("ACTION REQUIRED: paste each batch into ChatGPT, Claude, and Gemini's "
          "web chat separately, and save each model's response for compilation.")


if __name__ == "__main__":
    main()

