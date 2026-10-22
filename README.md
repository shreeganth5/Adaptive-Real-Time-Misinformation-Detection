# Adaptive Misinformation Detection & Credibility Scoring System

> **A Multi-Layer NLP and Rumor Propagation Network Model for Real-Time Truth Analysis & Enforcement**

---

## 📌 Overview

This project presents an end-to-end misinformation detection and real-time credibility scoring platform. Rather than relying on simple binary classification, the system integrates multiple analytical layers to compute an adaptive credibility index (0–100 scale) and evaluates viral spread risk through network propagation simulations:

1. **Semantic NLP Classification**: Transformer-based BERT inference (`bert-tiny-finetuned-fake-news-detection`) alongside TF-IDF + Random Forest baselines trained on the LIAR benchmark dataset.
2. **Sentiment & Emotion Analysis**: VADER-powered sentiment mitigation to detect emotional manipulation and sensationalism without penalizing legitimate breaking news.
3. **Speaker Reliability Quotient**: Historical credibility tracking using speaker profiles extracted from ground-truth fact-check databases.
4. **Real-Time Dynamic Verification**: Live cross-referencing against Google Fact Check Tools API and authoritative RSS feeds (PolitiFact, Google News).
5. **Propagation & Epidemic Modeling**: Scale-free Barabási-Albert network graph simulation using the SIR (Susceptible-Infectious-Recovered) epidemiological model to quantify post virality risk.
6. **Interactive Gradio Interface**: Professional dark-themed dashboard ("Precision Authority") offering real-time claim evaluation, radar charts, propagation cascades, and explainability breakdowns.

---

## 🏗️ System Architecture

```text
User Claim Input (Text + Speaker + Model Choice)
       │
       ├──► Layer 1: NLP Semantic Classification (BERT / TF-IDF + RF)
       ├──► Layer 2: Sentiment Manipulation Analysis (VADER)
       ├──► Layer 3: Historical Speaker Credibility Profiler
       ├──► Layer 4: External Verification (Google Fact Check Tools / RSS)
       │
       ▼
Adaptive Evidence Fusion (AEF) Engine
       │
       ├──► Unified Credibility Score (0 - 100)
       ├──► Actionable Policy Recommendation (Publish / Flag / Review / Block)
       └──► NetworkX SIR Propagation Cascade Simulation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/kadheerk49/Adaptive-Misinformation-Detection.git
cd Adaptive-Misinformation-Detection
```

### 2. Set Up Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the sample environment file:
```bash
cp .env.example .env
```
*(Optional)* Add your Google Fact Check Tools API Key inside `.env` to enable live web fact-checking:
```ini
GOOGLE_FACT_CHECK_API_KEY=your_api_key_here
```
> **Note**: The system works seamlessly in offline rule-based mode even without an external API key.

### 4. Launch the Application
```bash
python3 app.py
```
Open your browser at `http://127.0.0.1:7860` to access the interactive Gradio interface.

---

## 📂 Project Structure

```text
.
├── app.py                      # Main Gradio application & UI dashboard
├── run_pipeline.py             # Model training, evaluation, and pipeline test script
├── requirements.txt            # Python dependencies
├── .env.example                # Safe environment variable template
├── .gitignore                  # Git ignore rules for keys, logs, models & environments
├── liar_dataset/               # LIAR benchmark dataset (train, test, valid splits)
├── presentation.html           # Interactive project slide deck for reviews
├── review_guide.md             # Review script & demonstration guide
├── docs/                       # Project documentation & patent specifications
│   ├── PRODUCT.md              # Technical specification
│   ├── PROJECT_EXPLANATION.md  # Detailed module-by-module documentation
│   └── PATENT_INNOVATION.md    # Adaptive Evidence Fusion (AEF) patent documentation
├── src/                        # Core algorithmic modules
│   ├── adaptive_fusion.py      # Adaptive Evidence Fusion (AEF) engine
│   ├── credibility.py          # Unified credibility scoring logic
│   ├── data_loader.py          # LIAR dataset parser & preprocessor
│   ├── fact_check.py           # Google Fact Check Tools API client
│   ├── nlp_model.py            # Model loaders & classification engines
│   ├── pipeline.py             # Orchestrator integrating all evaluation layers
│   ├── propagation.py          # NetworkX SIR network diffusion simulator
│   ├── rss_verifier.py         # RSS feed claim scraper & matcher
│   └── semantic_verifier.py    # Semantic sentence similarity verification
└── static/                     # Custom stylesheet for the Gradio interface
    └── style.css
```

---

## 🛡️ Security & Privacy Notice
All sensitive configurations, local `.env` files, API keys, and machine learning model checkpoints are excluded from source control via `.gitignore`. Never commit active production credentials.
