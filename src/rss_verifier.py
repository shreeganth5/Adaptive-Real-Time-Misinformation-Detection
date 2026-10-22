import time
import feedparser
from urllib.parse import quote
try:
    from src.semantic_verifier import enhanced_search, aggregate_score
    _SEMANTIC_ENABLED = True
except Exception:
    _SEMANTIC_ENABLED = False
from difflib import SequenceMatcher

_FEED_CACHE = {}
FEED_TTL = 300

POLITIFACT_FEEDS = {
    "true": "https://www.politifact.com/rss/factchecks/?ruling=true",
    "mostly-true": "https://www.politifact.com/rss/factchecks/?ruling=mostly-true",
    "false": "https://www.politifact.com/rss/factchecks/?ruling=false",
    "pants-fire": "https://www.politifact.com/rss/factchecks/?ruling=pants-fire",
    "half-true": "https://www.politifact.com/rss/factchecks/?ruling=half-true",
    "barely-true": "https://www.politifact.com/rss/factchecks/?ruling=barely-true",
}


def _fetch_rss(url, max_items=20):
    now = time.time()
    if url in _FEED_CACHE and (now - _FEED_CACHE[url]["ts"] < FEED_TTL):
        return _FEED_CACHE[url]["items"]
    try:
        feed = feedparser.parse(url)
        items = []
        for entry in feed.entries[:max_items]:
            items.append({
                "title": entry.get("title", ""),
                "link": entry.get("link", ""),
                "summary": entry.get("summary", ""),
                "published": entry.get("published", ""),
            })
        _FEED_CACHE[url] = {"items": items, "ts": now}
        return items
    except Exception:
        return []


def _keyword_overlap(text_a, text_b):
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    return len(intersection) / min(len(words_a), len(words_b))


def _sequence_similarity(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _search_google_news(query, max_items=10):
    encoded = quote(query, safe="")
    url = f"https://news.google.com/rss/search?q={encoded}"
    return _fetch_rss(url, max_items)


def verify_claim(text, speaker=None):
    matches = []
    THRESHOLD = 0.45 if _SEMANTIC_ENABLED else 0.35

    # Gather raw candidates from PolitiFact feeds and Google News
    candidates = []
    for ruling, feed_url in POLITIFACT_FEEDS.items():
        items = _fetch_rss(feed_url, max_items=15)
        for item in items:
            combined = f"{item['title']} {item['summary']}"
            candidates.append({
                "title": item["title"],
                "link": item["link"],
                "source": "PolitiFact",
                "ruling": ruling,
                "combined": combined,
            })

    news_items = _search_google_news(text[:80])
    for item in news_items:
        candidates.append({
            "title": item["title"],
            "link": item["link"],
            "source": "Google News",
            "ruling": "unverified",
            "combined": item["title"],
        })

    # Apply semantic similarity if available, otherwise fallback to keyword/sequence similarity
    if _SEMANTIC_ENABLED:
        matches = enhanced_search(text, candidates, text_field="combined", threshold=THRESHOLD)
    else:
        for c in candidates:
            kw_score = _keyword_overlap(text, c["combined"])
            seq_score = _sequence_similarity(text, c["title"])
            sim = max(kw_score, seq_score)
            if sim >= THRESHOLD:
                matches.append({
                    "title": c["title"],
                    "link": c["link"],
                    "source": c["source"],
                    "ruling": c["ruling"],
                    "similarity": round(sim, 3),
                })

    matches.sort(key=lambda x: x["similarity"], reverse=True)
    matches = matches[:5]

    if not matches:
        return 0.5, [], "No RSS matches found"

    if _SEMANTIC_ENABLED:
        verification_score, _method = aggregate_score(matches)
    else:
        ruling_scores = {
            "true": 1.0,
            "mostly-true": 0.8,
            "half-true": 0.5,
            "barely-true": 0.3,
            "false": 0.1,
            "pants-fire": 0.0,
            "unverified": 0.5,
        }
        weighted_sum = 0.0
        weight_total = 0.0
        for m in matches:
            w = m["similarity"]
            s = ruling_scores.get(m["ruling"], 0.5)
            weighted_sum += s * w
            weight_total += w
        verification_score = weighted_sum / weight_total if weight_total > 0 else 0.5

    return verification_score, matches, f"Found {len(matches)} matching article(s)"
