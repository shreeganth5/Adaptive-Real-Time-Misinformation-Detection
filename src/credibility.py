import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from src.data_loader import clean_text
from src.rss_verifier import verify_claim
from src.fact_check import search_fact_checks

# Ensure VADER lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

# Initialize VADER analyzer
sia = SentimentIntensityAnalyzer()

def speaker_reliability(row):
    """
    Calculates speaker reliability score for a LIAR dataset row.
    Ratio of mostly-true and true statements to total statement credit history.
    """
    true_counts = float(row.get('mostly_true_cnt', 0) + row.get('true_cnt', 0))
    total_counts = float(
        row.get('barely_true_cnt', 0) +
        row.get('false_cnt', 0) +
        row.get('half_true_cnt', 0) +
        row.get('mostly_true_cnt', 0) +
        row.get('pants_on_fire_cnt', 0) +
        row.get('true_cnt', 0)
    )
    epsilon = 1e-6
    return true_counts / (total_counts + epsilon)

def get_speaker_reliability(speaker, speaker_profiles):
    """
    Looks up the speaker reliability score. If not found or if the speaker is empty,
    returns neutral reliability (0.5) - unknown doesn't mean unreliable.
    """
    if not speaker or not isinstance(speaker, str):
        return 0.50  # Unknown speakers get neutral reliability
        
    speaker_clean = speaker.strip().lower()
    
    # Check for generic/unknown speaker indicators
    unknown_indicators = ['unknown', 'anonymous', 'unnamed', 'unknown/unknown', 'n/a', '']
    if speaker_clean in unknown_indicators:
        return 0.50  # Neutral reliability for unknown speakers
    
    if speaker_clean in speaker_profiles:
        return speaker_profiles[speaker_clean]['reliability']
        
    return 0.50  # Speakers not in database get neutral reliability (don't penalize unknown)

def calculate_credibility_score(text, model, vectorizer, speaker_profiles, speaker=None, model_type="Pre-trained BERT"):
    """
    Calculates credibility score (0-100) combining three signals:
    - NLP Model classification confidence for the 'Real' class (70% weight)
    - Sentiment manipulation score using VADER compound (15% weight)
      (VADER penalty is adaptively scaled down for highly confident Real statements)
    - Speaker historical reliability (15% weight)
    
    Formula:
    score = (nlp_confidence * 0.7) + (sentiment_factor * 0.15) + (speaker_reliability * 0.15)
    """
    # 0. Conspiracy/Misinformation Keyword Detection (pre-NLP penalty)
    # Known conspiracy/misinformation patterns that should reduce confidence
    conspiracy_keywords = [
        'microchip', 'chips', 'flat earth', 'flat-earth', 'hoax', 'conspiracy',
        'cover-up', 'coverup', 'they don\'t want you to know', 'what they won\'t tell you',
        'mainstream media won\'t report', 'suppressed', 'censored', 'truth they hide',
        '5g', 'chemtrail', 'depopulation', 'new world order', 'nwo', 'illuminati',
        'fake moon landing', 'reptilian', 'lizard people', 'crisis actor',
        'false flag', 'crisis actors', 'plandemic', 'scamdemic'
    ]
    text_lower = text.lower()
    conspiracy_hits = sum(1 for kw in conspiracy_keywords if kw in text_lower)
    conspiracy_penalty = min(conspiracy_hits * 0.15, 0.50)  # Cap at 50% penalty
    
    # 1. NLP Model Confidence (probability of Real class, i.e., class 1)
    cleaned = clean_text(text)
    bert_confidence = 0.5
    
    # Length-based confidence adjustment: very short statements are less reliable
    word_count = len(text.split())
    length_penalty = 0.0
    if word_count < 5:
        length_penalty = 0.20  # Very short statements: reduce confidence by 20%
    elif word_count < 10:
        length_penalty = 0.10  # Short statements: reduce confidence by 10%
    
    # Try using the pre-trained/fine-tuned BERT classifier first
    try:
        if model_type in ["Pre-trained BERT", "Fine-tuned BERT"]:
            from src.nlp_model import get_bert_classifier
            classifier = get_bert_classifier(model_type)
            if classifier is not None:
                # Run inference on GPU
                res = classifier(text)[0]
                label = res['label'].upper()
                score = float(res['score'])
                
                # Map predictions dynamically
                # For model mrm8488/bert-tiny-finetuned-fake-news-detection or our local BERT:
                # LABEL_0 is FAKE (uncredible), LABEL_1 is REAL (credible)
                if 'REAL' in label or 'LABEL_1' in label or 'TRUE' in label:
                    bert_confidence = score
                else:
                    bert_confidence = 1.0 - score
                
                # Only reset if the ORIGINAL score was uncertain (around 0.5)
                # If BERT is confident (even if predicting FAKE), respect that
                if score > 0.45 and score < 0.55:
                    bert_confidence = 0.50  # Reset to neutral if model is genuinely uncertain
                    print(f"NLP Layer ({model_type}) - Predicted: {label} | Uncertain (score={score:.3f}), using neutral: {bert_confidence:.4f}")
                else:
                    print(f"NLP Layer ({model_type}) - Predicted: {label} | P(Real): {bert_confidence:.4f}")
            else:
                raise ImportError(f"BERT pipeline for {model_type} not initialized.")
        else:
            raise ValueError("Using RF model directly")
    except Exception as e:
        # Fallback to local TF-IDF + Random Forest model if torch/transformers is not yet installed or fails
        print(f"Falling back to local TF-IDF + Random Forest: {e}")
        if not cleaned:
            bert_confidence = 0.5
        else:
            text_vector = vectorizer.transform([cleaned])
            probs = model.predict_proba(text_vector)[0]
            bert_confidence = float(probs[1]) # Probability of class 1 (Real)
            print(f"NLP Layer (Random Forest Fallback) - P(Real): {bert_confidence:.4f}")
        
    # Store original BERT confidence before penalties
    original_bert_confidence = bert_confidence
    
    # Apply conspiracy keyword penalty to NLP confidence
    bert_confidence = max(0.0, bert_confidence - conspiracy_penalty)
    
    # Apply length-based penalty to NLP confidence
    bert_confidence = max(0.0, bert_confidence - length_penalty)
    
    if conspiracy_penalty > 0:
        print(f"Conspiracy Detection - {conspiracy_hits} keyword(s) matched | Penalty: -{conspiracy_penalty:.2f} | Adjusted P(Real): {bert_confidence:.4f}")
    if length_penalty > 0:
        print(f"Length Adjustment - {word_count} words | Penalty: -{length_penalty:.2f} | Adjusted P(Real): {bert_confidence:.4f}")
    
    # 2. VADER Sentiment manipulation
    # VADER returns a compound score between -1 and 1
    # Extreme emotional speech (highly negative/positive) indicates sentiment manipulation
    sentiment_scores = sia.polarity_scores(text)
    sentiment_compound = float(sentiment_scores['compound'])
    sentiment_manipulation = abs(sentiment_compound)
    
    # Adaptive Sentiment Mitigation:
    # If the NLP model is highly confident that a statement is credible (P(Real) >= 0.75),
    # we progressively scale down the VADER sentiment penalty. Geopolitical conflicts are
    # sad/intense but completely real, so they shouldn't trigger high manipulation penalties.
    if bert_confidence >= 0.75:
        # Scale factor goes from 1.0 (at P(Real)=0.75) down to 0.0 (at P(Real)=1.0)
        penalty_scale = (1.0 - bert_confidence) / 0.25
        adjusted_sentiment_manipulation = sentiment_manipulation * penalty_scale
        print(f"Adaptive Sentiment - P(Real)={bert_confidence:.3f} >= 0.75 | Sentiment compound={sentiment_compound:.3f} | Penalty scaled by {penalty_scale:.3f} to {adjusted_sentiment_manipulation:.3f}")
    else:
        adjusted_sentiment_manipulation = sentiment_manipulation
        
    sentiment_factor = 1.0 - adjusted_sentiment_manipulation
    
    # 3. Speaker reliability
    speaker_reliability_val = get_speaker_reliability(speaker, speaker_profiles)
    
    # ── Cross-Verification: RSS + Google Fact Check API ──────────────
    verification_score, rss_matches, rss_summary = verify_claim(text, speaker)

    fact_check_score, fact_check_claims, fact_check_summary = search_fact_checks(text)

    # ── External Verification Priority Logic ─────────────────────────
    # When external fact-checking sources are available, they take precedence
    # because they represent human-verified judgments vs. statistical patterns.
    
    has_fact_check = fact_check_score is not None
    has_rss_matches = len(rss_matches) > 0
    
    if has_fact_check and has_rss_matches:
        # Both available: Fact-check dominates (75%), RSS confirms (25%)
        combined_verification = (fact_check_score * 0.75) + (verification_score * 0.25)
        verification_source = "Fact Check API + RSS"
        verification_weight = 0.50  # 50% weight when external verification exists
        external_verification_active = True
    elif has_fact_check:
        # Only fact-check: use it as primary signal
        combined_verification = fact_check_score
        verification_source = "Fact Check API"
        verification_weight = 0.50
        external_verification_active = True
    elif has_rss_matches:
        # Only RSS: use it with moderate weight
        combined_verification = verification_score
        verification_source = "RSS only"
        verification_weight = 0.35
        external_verification_active = True
    else:
        # No external verification: fall back to NLP-heavy weighting
        combined_verification = verification_score
        verification_source = "None (NLP only)"
        verification_weight = 0.15
        external_verification_active = False

    # ── NLP Confidence Calibration ───────────────────────────────────
    # AGGRESSIVE: Trust NLP model heavily - it's trained on fake news detection
    if external_verification_active:
        if combined_verification <= 0.2:
            # External sources strongly contradict NLP
            nlp_weight = 0.50
            sentiment_weight = 0.10
            speaker_weight = 0.10
            calibration_note = "NLP down-weighted (strong external contradiction)"
        elif combined_verification >= 0.8:
            # External sources strongly support NLP
            nlp_weight = 0.60
            sentiment_weight = 0.10
            speaker_weight = 0.10
            calibration_note = "NLP confirmed (strong external support)"
        else:
            # Normal case - trust NLP heavily
            nlp_weight = 0.60
            sentiment_weight = 0.10
            speaker_weight = 0.10
            calibration_note = "NLP primary (standard calibration)"
    else:
        # No external verification — rely VERY heavily on NLP
        nlp_weight = 0.75
        sentiment_weight = 0.10
        speaker_weight = 0.10
        verification_weight = 0.05  # Reduce verification weight when no data
        calibration_note = "NLP-heavy (no external verification)"

    # ── Final Score ─────────────────────────────────────────────────
    score_fraction = (
        (bert_confidence * nlp_weight)
        + (sentiment_factor * sentiment_weight)
        + (speaker_reliability_val * speaker_weight)
        + (combined_verification * verification_weight)
    )
    credibility = score_fraction * 100.0

    # ── Simplified Classification Logic ────────────────────────────
    # Trust the NLP model primarily - if it's confident, classify accordingly
    # Only override when external verification is VERY strong
    if bert_confidence >= 0.75 and external_verification_active and combined_verification <= 0.2:
        # NLP is confident BUT external sources strongly contradict
        label_verdict = "Fake"
        action = "Block"
    elif bert_confidence >= 0.75:
        # NLP is confident and no strong contradiction → REAL
        label_verdict = "Real"
        action = "Monitor"
    elif bert_confidence <= 0.25 and external_verification_active and combined_verification <= 0.3:
        # NLP is uncertain AND external sources contradict → FAKE
        label_verdict = "Fake"
        action = "Block"
    elif credibility >= 60.0:
        # Overall score is decent → REAL
        label_verdict = "Real"
        action = "Monitor"
    elif credibility >= 40.0:
        # Middle range → UNCERTAIN
        label_verdict = "Uncertain"
        action = "Flag"
    else:
        # Low score → FAKE
        label_verdict = "Fake"
        action = "Block"

    # ── Explainability Breakdown ────────────────────────────────────
    explainability = {
        'nlp_contribution': round(bert_confidence * nlp_weight * 100, 2),
        'sentiment_contribution': round(sentiment_factor * sentiment_weight * 100, 2),
        'speaker_contribution': round(speaker_reliability_val * speaker_weight * 100, 2),
        'verification_contribution': round(combined_verification * verification_weight * 100, 2),
        'verification_source': verification_source,
        'calibration_note': calibration_note,
        'fact_check_claims': fact_check_claims,
        'fact_check_summary': fact_check_summary,
        'rss_matches': rss_matches,
        'rss_summary': rss_summary,
    }

    return {
        'credibility_score': round(credibility, 2),
        'classification': label_verdict,
        'recommended_action': action,
        'bert_confidence': round(bert_confidence, 4),
        'original_bert_confidence': round(original_bert_confidence, 4),  # Before penalties
        'sentiment_compound': round(sentiment_compound, 4),
        'speaker_reliability': round(speaker_reliability_val, 4),
        'verification_score': round(combined_verification, 4),
        'rss_matches': rss_matches,
        'rss_summary': rss_summary,
        'fact_check_claims': fact_check_claims,
        'fact_check_summary': fact_check_summary,
        'explainability': explainability,
    }

