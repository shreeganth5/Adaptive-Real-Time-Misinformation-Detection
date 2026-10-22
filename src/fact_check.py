import os
import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))

FACT_CHECK_API_KEY = os.getenv('GOOGLE_FACT_CHECK_API_KEY')
if not FACT_CHECK_API_KEY:
    import logging
    logging.warning("GOOGLE_FACT_CHECK_API_KEY not set — fact-check lookups will fail silently.")
FACT_CHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

# Verdict mapping: Google API textRating -> numeric score
VERDICT_SCORES = {
    'True': 1.0,
    'Mostly True': 0.8,
    'Mixture': 0.5,
    'Mostly False': 0.2,
    'False': 0.0,
    'Pants on Fire': 0.0,
    # Some orgs use these variants
    'TRUE': 1.0,
    'FALSE': 0.0,
    'partly true': 0.5,
}

_cache = {}  # query -> (score, claims, summary)


def _verdict_to_score(rating_text):
    if not rating_text:
        return 0.5
    for key, val in VERDICT_SCORES.items():
        if key.lower() in rating_text.lower():
            return val
    return 0.5  # unknown verdict -> neutral


def search_fact_checks(query, max_results=5):
    """
    Query Google Fact Check Tools API.
    Returns (combined_score, claims_list, summary_string).
    """
    if not FACT_CHECK_API_KEY:
        return None, [], "Fact Check API key not configured"

    # Cache check
    cache_key = query.lower().strip()[:100]
    if cache_key in _cache:
        return _cache[cache_key]

    try:
        params = {
            'key': FACT_CHECK_API_KEY,
            'query': query[:200],  # API limit
            'pageSize': max_results,
        }
        resp = requests.get(FACT_CHECK_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        claims = []
        if 'claims' in data:
            for claim in data['claims'][:max_results]:
                claim_text = claim.get('text', '')
                claimant = claim.get('claimant', 'Unknown')
                review = claim.get('claimReview', [{}])
                if not review:
                    continue
                review = review[0]
                publisher = review.get('publisher', {}).get('name', 'Unknown')
                title = review.get('title', '')
                url = review.get('url', '')
                rating_text = review.get('textualRating', '')
                score = _verdict_to_score(rating_text)

                claims.append({
                    'claim_text': claim_text,
                    'claimant': claimant,
                    'publisher': publisher,
                    'title': title,
                    'url': url,
                    'rating': rating_text,
                    'score': score,
                })

        if claims:
            avg_score = sum(c['score'] for c in claims) / len(claims)
            publishers = list({c['publisher'] for c in claims})
            summary = f"Found {len(claims)} fact-check(s) from {', '.join(publishers[:3])}"
        else:
            avg_score = None
            summary = "No fact-checks found for this query"

        result = (avg_score, claims, summary)
        _cache[cache_key] = result
        return result

    except requests.exceptions.RequestException as e:
        print(f"[TARP] Fact Check API error: {e}")
        return None, [], f"API request failed: {str(e)[:80]}"
    except (KeyError, ValueError) as e:
        print(f"[TARP] Fact Check API parse error: {e}")
        return None, [], "Failed to parse API response"


def format_fact_check_display(claims):
    """Format claims list for UI display."""
    if not claims:
        return []
    rows = []
    for c in claims:
        rows.append({
            "Publisher": c['publisher'],
            "Rating": c['rating'],
            "Claim": c['claim_text'][:100],
            "Score": f"{c['score']:.1f}",
            "URL": c.get('url', ''),
        })
    return rows
