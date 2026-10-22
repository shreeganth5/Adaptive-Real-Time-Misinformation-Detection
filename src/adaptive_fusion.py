"""
Adaptive Evidence Fusion Engine (AEF)
======================================
Novel algorithm for patentable misinformation detection.

Core Innovation:
1. Conflict-Aware Evidence Fusion - Detects and resolves conflicting evidence
2. Dynamic Weight Calibration - Automatically adjusts source weights based on evidence quality
3. Propagation-Aware Credibility Index - Considers potential harm if misinformation spreads

This represents a significant improvement over simple weighted averaging.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class EvidenceSource:
    """Represents a single evidence source with its confidence and reliability."""
    name: str
    score: float  # 0-1, where 1 = completely true
    confidence: float  # 0-1, how confident we are in this score
    reliability: float  # 0-1, historical accuracy of this source
    weight: float = 0.0  # Calculated dynamically


class AdaptiveEvidenceFusionEngine:
    """
    Novel algorithm that fuses multiple evidence sources with conflict detection
    and dynamic weight adjustment.
    
    Patentable aspects:
    1. Conflict detection using multi-dimensional evidence divergence
    2. Entropy-based weight redistribution during conflicts
    3. Confidence-calibrated source trust
    4. Propagation impact modifier
    """
    
    def __init__(
        self,
        conflict_threshold: float = 0.50,  # Increased from 0.30 - only trigger on STRONG conflicts
        high_confidence_threshold: float = 0.85,
        propagation_impact_weight: float = 0.10  # Reduced from 0.15 - less impact from propagation
    ):
        """
        Initialize the AEF engine.
        
        Args:
            conflict_threshold: Minimum divergence to trigger conflict resolution
            high_confidence_threshold: Threshold for "highly confident" sources
            propagation_impact_weight: How much propagation risk affects final score
        """
        self.conflict_threshold = conflict_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.propagation_impact_weight = propagation_impact_weight
    
    def detect_evidence_conflict(self, sources: List[EvidenceSource]) -> Tuple[bool, float]:
        """
        Detect if there are conflicting evidence sources.
        
        Uses multi-dimensional divergence:
        - Score divergence (are sources disagreeing on truthfulness?)
        - Confidence divergence (are sources equally confident?)
        - Reliability divergence (do we trust sources equally?)
        
        Returns:
            (has_conflict, conflict_intensity)
        """
        if len(sources) < 2:
            return False, 0.0
        
        scores = np.array([s.score for s in sources])
        confidences = np.array([s.confidence for s in sources])
        reliabilities = np.array([s.reliability for s in sources])
        
        # Dimension 1: Score divergence (standard deviation)
        score_std = np.std(scores)
        
        # Dimension 2: Confidence-weighted divergence
        # High-confidence sources disagreeing = stronger conflict
        confidence_weighted_std = np.average(
            np.abs(scores - np.mean(scores)),
            weights=confidences
        )
        
        # Dimension 3: Reliability-weighted divergence
        # Trusted sources disagreeing = stronger conflict
        reliability_weighted_std = np.average(
            np.abs(scores - np.mean(scores)),
            weights=reliabilities
        )
        
        # Combined conflict intensity (weighted combination)
        conflict_intensity = (
            0.4 * score_std +
            0.35 * confidence_weighted_std +
            0.25 * reliability_weighted_std
        )
        
        has_conflict = conflict_intensity > self.conflict_threshold
        
        return has_conflict, conflict_intensity
    
    def calculate_entropy_weights(self, sources: List[EvidenceSource]) -> np.ndarray:
        """
        Calculate weights using information entropy during conflicts.
        
        Novel approach: Sources with higher information content (lower entropy)
        get more weight during conflicts.
        """
        scores = np.array([s.score for s in sources])
        confidences = np.array([s.confidence for s in sources])
        reliabilities = np.array([s.reliability for s in sources])
        
        # Calculate information content for each source
        # Higher confidence + higher reliability = more information
        information_content = confidences * reliabilities
        
        # Normalize to get weights
        total_info = np.sum(information_content)
        if total_info > 0:
            weights = information_content / total_info
        else:
            weights = np.ones(len(sources)) / len(sources)
        
        return weights
    
    def calculate_confidence_weights(self, sources: List[EvidenceSource]) -> np.ndarray:
        """
        Calculate weights based on source confidence and reliability.
        
        Used when there's no conflict - trust the most reliable sources.
        """
        # Weighted combination of confidence and reliability
        source_quality = np.array([
            s.confidence * 0.4 + s.reliability * 0.6
            for s in sources
        ])
        
        # Apply softmax for smooth weight distribution
        exp_scores = np.exp(source_quality * 3)  # Temperature=3 for moderate sharpness
        weights = exp_scores / np.sum(exp_scores)
        
        return weights
    
    def calculate_propagation_impact_modifier(
        self,
        virality_risk: str,
        network_metrics: Dict
    ) -> float:
        """
        Calculate how much propagation risk should modify the truth score.
        
        Novel concept: Even if something is moderately credible, if it has
        high viral potential, we should be more cautious.
        
        Args:
            virality_risk: "High", "Medium", or "Low"
            network_metrics: Dict with network metrics from propagation analysis
        
        Returns:
            Modifier between 0 and 1 (higher = more cautious)
        """
        # Base risk from virality classification
        virality_map = {"High": 0.8, "Medium": 0.5, "Low": 0.2}
        base_risk = virality_map.get(virality_risk, 0.5)
        
        # Network-based risk factors
        r0 = network_metrics.get('r0', 1.0)  # Reproduction number
        infection_ratio = network_metrics.get('infection_ratio', 0.0)
        
        # Normalize R0 (assume R0 > 3 is very high risk)
        r0_factor = min(r0 / 3.0, 1.0)
        
        # Combine factors
        propagation_risk = (
            0.5 * base_risk +
            0.3 * r0_factor +
            0.2 * infection_ratio
        )
        
        return min(propagation_risk, 1.0)
    
    def fuse_evidence(
        self,
        nlp_score: float,
        nlp_confidence: float,
        sentiment_score: float,
        sentiment_confidence: float,
        speaker_reliability: float,
        speaker_confidence: float,
        fact_check_score: Optional[float],
        fact_check_confidence: float,
        rss_score: float,
        rss_confidence: float,
        virality_risk: str,
        network_metrics: Dict
    ) -> Dict:
        """
        Main fusion algorithm - combines all evidence sources.
        
        This is the patentable core: conflict-aware adaptive fusion with
        propagation impact modification.
        
        Returns:
            Dict with final score, weights used, and explainability data
        """
        # Create evidence sources
        sources = [
            EvidenceSource("NLP", nlp_score, nlp_confidence, 0.75),
            EvidenceSource("Sentiment", sentiment_score, sentiment_confidence, 0.60),
            EvidenceSource("Speaker", speaker_reliability, speaker_confidence, 0.70),
        ]
        
        # Add fact-check if available
        if fact_check_score is not None:
            sources.append(EvidenceSource("FactCheck", fact_check_score, fact_check_confidence, 0.95))
        
        # Add RSS verification
        sources.append(EvidenceSource("RSS", rss_score, rss_confidence, 0.65))
        
        # Step 1: Detect conflicts
        has_conflict, conflict_intensity = self.detect_evidence_conflict(sources)
        
        # NOVEL: High-confidence NLP override
        # If NLP is very confident (≥0.90), it should dominate regardless of external sources
        # This prevents false positives from noisy external data
        if nlp_confidence >= 0.90:
            # Force NLP dominance - use fixed weights instead of conflict-based
            weights = np.array([0.70, 0.10, 0.10, 0.05, 0.05])  # NLP gets 70%
            if len(sources) == 3:  # No fact-check
                weights = np.array([0.75, 0.15, 0.10])  # NLP gets 75%
            resolution_method = "nlp_confidence_override"
            has_conflict = False  # Suppress conflict display
            conflict_intensity = 0.0
        # Step 2: Calculate weights based on conflict status
        elif has_conflict:
            # CONFLICT MODE: Use entropy-based weights
            weights = self.calculate_entropy_weights(sources)
            resolution_method = "entropy_based"
        else:
            # HARMONY MODE: Use confidence-based weights
            weights = self.calculate_confidence_weights(sources)
            resolution_method = "confidence_based"
        
        # Step 3: Calculate weighted score
        scores = np.array([s.score for s in sources])
        base_truth_score = np.sum(weights * scores)
        
        # Step 4: Apply propagation impact modifier
        propagation_modifier = self.calculate_propagation_impact_modifier(
            virality_risk, network_metrics
        )
        
        # Novel formula: Reduce truth score based on propagation risk
        # If something is likely to spread virally, we're more cautious
        final_score = base_truth_score * (1 - self.propagation_impact_weight * propagation_modifier)
        
        # Ensure score is in valid range
        final_score = np.clip(final_score, 0.0, 1.0)
        
        # Step 5: Generate explainability data
        explainability = {
            'base_score': round(float(base_truth_score), 4),
            'final_score': round(float(final_score), 4),
            'conflict_detected': has_conflict,
            'conflict_intensity': round(float(conflict_intensity), 4),
            'resolution_method': resolution_method,
            'propagation_modifier': round(float(propagation_modifier), 4),
            'source_weights': {
                source.name: round(float(weight), 4)
                for source, weight in zip(sources, weights)
            },
            'source_scores': {
                source.name: round(float(source.score), 4)
                for source in sources
            }
        }
        
        return {
            'truth_confidence': final_score,
            'base_truth_score': base_truth_score,
            'credibility_score': final_score * 100,  # Convert to 0-100 scale
            'conflict_detected': has_conflict,
            'conflict_intensity': conflict_intensity,
            'resolution_method': resolution_method,
            'propagation_impact': propagation_modifier,
            'explainability': explainability
        }


def calculate_misinformation_impact_index(
    truth_confidence: float,
    virality_risk: str,
    network_metrics: Dict,
    audience_vulnerability: float = 0.5
) -> Dict:
    """
    Misinformation Impact Index (MII) - Novel metric combining:
    - Falsehood probability (1 - truth_confidence)
    - Virality potential (from network analysis)
    - Audience vulnerability (context-dependent)
    
    MII = (1 - Truth_Confidence) × Virality_Potential × Audience_Vulnerability
    
    This answers: "Is it fake, and how much harm can it cause if it spreads?"
    
    Args:
        truth_confidence: 0-1 score of how true the claim is
        virality_risk: "High", "Medium", or "Low"
        network_metrics: Network propagation metrics
        audience_vulnerability: 0-1 score of target audience susceptibility
    
    Returns:
        Dict with MII score and risk classification
    """
    # Calculate falsehood probability
    falsehood_probability = 1.0 - truth_confidence
    
    # Calculate virality potential from network metrics
    virality_map = {"High": 0.9, "Medium": 0.6, "Low": 0.3}
    virality_potential = virality_map.get(virality_risk, 0.5)
    
    # Enhance with network R0 if available
    r0 = network_metrics.get('r0', 1.0)
    r0_enhancement = min(r0 / 5.0, 1.0)  # Normalize, cap at 1.0
    virality_potential = 0.7 * virality_potential + 0.3 * r0_enhancement
    
    # Calculate MII
    mii = falsehood_probability * virality_potential * audience_vulnerability
    
    # Classify impact
    if mii >= 0.6:
        impact_level = "CRITICAL"
        action = "IMMEDIATE ACTION REQUIRED"
    elif mii >= 0.4:
        impact_level = "HIGH"
        action = "PRIORITY MONITORING"
    elif mii >= 0.2:
        impact_level = "MODERATE"
        action = "STANDARD MONITORING"
    else:
        impact_level = "LOW"
        action = "ROUTINE MONITORING"
    
    return {
        'mii_score': round(mii, 4),
        'falsehood_probability': round(falsehood_probability, 4),
        'virality_potential': round(virality_potential, 4),
        'audience_vulnerability': round(audience_vulnerability, 4),
        'impact_level': impact_level,
        'recommended_action': action
    }


# Convenience function for integration with existing pipeline
def adaptive_fusion_analysis(
    nlp_confidence: float,
    sentiment_compound: float,
    speaker_reliability: float,
    fact_check_score: Optional[float],
    rss_score: float,
    virality_risk: str,
    network_metrics: Dict,
    nlp_confidence_after_penalties: Optional[float] = None
) -> Dict:
    """
    High-level interface for the Adaptive Evidence Fusion Engine.
    
    This can be integrated into the existing pipeline.py
    """
    engine = AdaptiveEvidenceFusionEngine()
    
    # Convert inputs to EvidenceSource format
    # Sentiment: convert compound (-1 to 1) to truth score (0 to 1)
    # High absolute sentiment = potential manipulation
    sentiment_truth_score = 1.0 - abs(sentiment_compound)
    sentiment_confidence = 0.7  # VADER is reasonably confident
    
    # RSS score is already 0-1
    rss_confidence = 0.6
    
    # Fact-check confidence
    fact_check_confidence = 0.9 if fact_check_score is not None else 0.0
    
    # Use original confidence (before penalties) for override logic
    # nlp_confidence parameter already contains the original (pre-penalty) value from pipeline.py
    # nlp_confidence_after_penalties is used for the actual fused score to respect penalties
    nlp_score_final = nlp_confidence_after_penalties if nlp_confidence_after_penalties is not None else nlp_confidence
    
    # Run fusion
    fusion_result = engine.fuse_evidence(
        nlp_score=nlp_score_final,
        nlp_confidence=nlp_confidence,  # Use original confidence for override check
        sentiment_score=sentiment_truth_score,
        sentiment_confidence=sentiment_confidence,
        speaker_reliability=speaker_reliability,
        speaker_confidence=0.7,
        fact_check_score=fact_check_score,
        fact_check_confidence=fact_check_confidence,
        rss_score=rss_score,
        rss_confidence=rss_confidence,
        virality_risk=virality_risk,
        network_metrics=network_metrics
    )
    
    # Calculate MII
    mii_result = calculate_misinformation_impact_index(
        truth_confidence=fusion_result['truth_confidence'],
        virality_risk=virality_risk,
        network_metrics=network_metrics,
        audience_vulnerability=0.5  # Default, can be made dynamic
    )
    
    return {
        **fusion_result,
        'mii': mii_result
    }