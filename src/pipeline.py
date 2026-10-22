import os
from src.nlp_model import load_model_artifacts
from src.credibility import calculate_credibility_score
from src.propagation import generate_propagation_graph, calculate_network_metrics, visualize_propagation_graph
from src.adaptive_fusion import adaptive_fusion_analysis

# Module level cache for model artifacts to enable fast inference
_MODEL = None
_VECTORIZER = None
_SPEAKER_PROFILES = None

def load_pipeline_artifacts(artifacts_dir='outputs'):
    """
    Loads and caches the trained model artifacts.
    """
    global _MODEL, _VECTORIZER, _SPEAKER_PROFILES
    
    if _MODEL is None or _VECTORIZER is None or _SPEAKER_PROFILES is None:
        _MODEL, _VECTORIZER, _SPEAKER_PROFILES = load_model_artifacts(artifacts_dir)
        
    return _MODEL, _VECTORIZER, _SPEAKER_PROFILES

def analyze_news(text, speaker=None, artifacts_dir='outputs', save_graph_path=None, model_type="Pre-trained BERT"):
    """
    Unified pipeline function.
    Combines:
    1. NLP Classifier (TF-IDF + Random Forest or BERT)
    2. Sentiment Intensity Penalty (VADER)
    3. Source Credibility Check (LIAR credit records)
    4. Propagation Cascade Simulation (NetworkX scale-free cascade)
    
    Returns a unified analysis payload.
    """
    # Ensure artifacts are loaded
    try:
        model, vectorizer, speaker_profiles = load_pipeline_artifacts(artifacts_dir)
    except FileNotFoundError:
        # If running from a test script or environment where they haven't been trained yet,
        # we can raise a clear message.
        raise FileNotFoundError(
            "Trained model artifacts not found! Please run 'run_pipeline.py' first to train the NLP classifier."
        )
        
    # 1. Run Credibility Scoring Layer (incorporates NLP, Sentiment, Speaker Reliability)
    cred_result = calculate_credibility_score(text, model, vectorizer, speaker_profiles, speaker, model_type)
    
    # 2. Run Propagation Network Layer
    # Graph size adapts dynamically based on credibility score
    score = cred_result['credibility_score']
    G, num_nodes, num_edges, virality_risk = generate_propagation_graph(score)
    
    # Calculate graph metrics
    net_metrics = calculate_network_metrics(G)
    
    # Generate visualization if path is provided
    if save_graph_path:
        visualize_propagation_graph(G, virality_risk, save_graph_path)
    
    # 3. NOVEL: Adaptive Evidence Fusion Engine
    # Patentable algorithm that detects conflicts and dynamically reweights sources
    # Pass original BERT confidence (before penalties) for override logic
    fusion_result = adaptive_fusion_analysis(
        nlp_confidence=cred_result.get('original_bert_confidence', cred_result['bert_confidence']),
        nlp_confidence_after_penalties=cred_result['bert_confidence'],
        sentiment_compound=cred_result['sentiment_compound'],
        speaker_reliability=cred_result['speaker_reliability'],
        fact_check_score=cred_result.get('verification_score'),
        rss_score=cred_result.get('verification_score', 0.5),
        virality_risk=virality_risk,
        network_metrics=net_metrics
    )
    
    # 4. Formulate Recommended Action
    # Use adaptive fusion score for final classification
    adaptive_score = fusion_result['credibility_score']
    
    if adaptive_score <= 40.0:
        label_verdict = "Fake"
        action = "Block"
    elif adaptive_score <= 70.0:
        label_verdict = "Uncertain"
        action = "Flag"
    else:
        label_verdict = "Real"
        action = "Monitor"
    
    fusion_expl = fusion_result.get('explainability', {})
    weights = fusion_expl.get('source_weights', {})
    scores = fusion_expl.get('source_scores', {})
    
    # Scale contributions based on propagation modifier so they sum up to final score
    scale_factor = (1.0 - 0.10 * fusion_expl.get('propagation_modifier', 0.0)) * 100.0
    
    nlp_contrib = weights.get('NLP', 0.0) * scores.get('NLP', 0.0) * scale_factor
    sentiment_contrib = weights.get('Sentiment', 0.0) * scores.get('Sentiment', 0.0) * scale_factor
    speaker_contrib = weights.get('Speaker', 0.0) * scores.get('Speaker', 0.0) * scale_factor
    verification_contrib = (
        weights.get('FactCheck', 0.0) * scores.get('FactCheck', 0.0) +
        weights.get('RSS', 0.0) * scores.get('RSS', 0.0)
    ) * scale_factor
    
    # Determine active sources
    has_fc = 'FactCheck' in weights
    has_rss = 'RSS' in weights
    if has_fc and has_rss:
        v_source = "Fact Check + RSS"
    elif has_fc:
        v_source = "Fact Check API"
    elif has_rss:
        v_source = "RSS Feed"
    else:
        v_source = "None"
        
    res_method = fusion_expl.get('resolution_method', 'N/A')
    if res_method == "nlp_confidence_override":
        cal_note = "NLP Confidence Override"
    elif res_method == "entropy_based":
        cal_note = "Entropy-based Conflict"
    else:
        cal_note = "Confidence-based Harmony"
        
    explainability_payload = {
        'nlp_contribution': nlp_contrib,
        'sentiment_contribution': sentiment_contrib,
        'speaker_contribution': speaker_contrib,
        'verification_contribution': verification_contrib,
        'verification_source': v_source,
        'calibration_note': cal_note,
        **fusion_expl
    }

    return {
        'text': text,
        'speaker': speaker if speaker else "Unknown/Anonymous",
        'classification': label_verdict,
        'credibility_score': adaptive_score,
        'virality_risk': virality_risk,
        'recommended_action': action,
        'bert_confidence': cred_result['bert_confidence'],
        'sentiment': cred_result['sentiment_compound'],
        'speaker_reliability': cred_result['speaker_reliability'],
        'verification_score': cred_result.get('verification_score', 0.5),
        'rss_matches': cred_result.get('rss_matches', []),
        'rss_summary': cred_result.get('rss_summary', ''),
        'fact_check_claims': cred_result.get('fact_check_claims', []),
        'fact_check_summary': cred_result.get('fact_check_summary', ''),
        'explainability': explainability_payload,
        'network_nodes': num_nodes,
        'network_edges': num_edges,
        'top_spreaders': net_metrics['top_centrality'],
        'r0': net_metrics['r0'],
        'peak_infected': net_metrics['peak_infected'],
        'total_ever_infected': net_metrics['total_ever_infected'],
        'infection_ratio': net_metrics['infection_ratio'],
        'peak_step': net_metrics['peak_step'],
        'epidemic_history': net_metrics['history'],
        'graph_object': G,
        # Novel metrics from Adaptive Evidence Fusion Engine
        'adaptive_fusion': fusion_result,
        'mii': fusion_result.get('mii', {}),
        'conflict_detected': fusion_result.get('conflict_detected', False),
        'conflict_intensity': fusion_result.get('conflict_intensity', 0.0),
        'resolution_method': fusion_result.get('resolution_method', 'N/A'),
        'propagation_impact': fusion_result.get('propagation_impact', 0.0)
    }
