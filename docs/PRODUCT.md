# TARP - Trustworthiness Analysis & Retrieval Pipeline

Misinformation detection tool. Fuses NLP classification, sentiment analysis, source credibility, and epidemic propagation modeling into a single credibility score.

## Stack

- **Backend**: Python / Flask (serves Gradio UI)
- **UI**: Gradio with custom dark CSS ("Precision Authority" theme)
- **NLP**: scikit-learn TF-IDF + Random Forest classifier, optional BERT via `sentence-transformers`
- **Verification**: RSS feed matching (PolitiFact rulings, Google News), optional semantic similarity via `sentence-transformers`
- **Propagation**: NetworkX SIR epidemic simulation on Barabási-Albert scale-free networks
- **Data**: LIAR dataset for training, VADER for sentiment

## Architecture

```
app.py                          # Flask + Gradio entry point
src/
  pipeline.py                   # Unified analyze_news() — orchestrates all layers
  nlp_model.py                  # TF-IDF + RF training, BERT inference, model loading
  credibility.py                # Credibility scoring: fuses NLP, sentiment, speaker, verification
  propagation.py                # SIR simulation, graph building, matplotlib visualization
  rss_verifier.py               # PolitiFact RSS + Google News RSS matching
  semantic_verifier.py          # sentence-transformers semantic search (optional)
  explainability.py             # LIME/SHAP-style feature attribution
  speaker_profiles.py           # Speaker reliability profiles from LIAR dataset
  preprocessing.py              # Text cleaning, lemmatization
  train_model.py                # CLI training script
run_pipeline.py                 # Full pipeline: train + evaluate + visualizations
outputs/                        # Trained models, graphs, evaluation reports
```

## Key Flows

1. **Analyze**: User text → NLP classifier (RF or BERT) → sentiment (VADER) → speaker reliability → RSS/semantic verification → fused credibility score [0-100] → SIR propagation sim → result dict with all signals + network metrics + recommended action
2. **Train**: `run_pipeline.py` → loads LIAR dataset → trains TF-IDF + RF → saves model artifacts to `outputs/`
3. **Propagate**: credibility score → network size + β parameter → SIR simulation → epidemic curve + virality risk classification

## Design Direction

Dark theme. Precision Authority. Deep charcoal backgrounds (#10121A, #131621) with cool blue-grays and amber/gold accents. Academic credibility over SaaS aesthetics. Monospace display font (JetBrains Mono) with sans-serif body (Inter). Zero emojis, zero gradient cards.

## Commands

```bash
python run_pipeline.py          # Train models + generate evaluations
python -m src.train_model       # Train NLP classifier only
python app.py                   # Launch Gradio UI on port 7860
```

## Constraints

- `outputs/` directory must exist with trained models before `app.py` can run
- BERT mode requires `sentence-transformers` and `torch` (not in default requirements)
- RSS verification depends on live PolitiFact/Google News feeds — no offline fallback beyond keyword matching
- Matplotlib uses `Agg` backend (headless) for graph generation
