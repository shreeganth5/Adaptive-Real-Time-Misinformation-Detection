# TARP: Truth Analysis & Recognition Pipeline
## Faculty Presentation Guide

---

## 1. PROJECT OVERVIEW

**TARP** is a real-time misinformation detection system that uses multiple AI techniques to verify the credibility of statements. It combines neural networks, sentiment analysis, speaker reliability tracking, and external fact-checking APIs to provide a comprehensive credibility score.

### Key Features:
- **Multi-signal credibility scoring** (0-100 scale)
- **Real-time analysis** using pre-trained BERT models
- **External verification** via Google Fact Check API and RSS feeds
- **Propagation risk modeling** using network graphs
- **Explainable AI** - shows why a statement was classified a certain way

---

## 2. HOW IT WORKS - THE PIPELINE

### Step 1: Input Processing
```
User Input → Text + Speaker Name + Model Selection
```

### Step 2: Multi-Layer Analysis

#### Layer 1: NLP Classification (BERT Model)
- Uses **pre-trained BERT** (mrm8488/bert-tiny-finetuned-fake-news-detection)
- Classifies statements as REAL or FAKE
- Returns confidence score (0-1)
- **Special handling:**
  - Conspiracy keywords (microchip, flat earth, hoax) → penalty applied
  - Short statements (<10 words) → reduced confidence
  - Example: "COVID vaccines contain microchips" → BERT says 99.7% Real, but conspiracy penalty reduces it to 49.7%

#### Layer 2: Sentiment Analysis (VADER)
- Detects emotional manipulation
- High emotional language = potential manipulation
- **Adaptive mitigation:** If NLP is highly confident (>75%), sentiment penalty is reduced
- Example: Geopolitical statements with strong sentiment but factual content

#### Layer 3: Speaker Reliability
- Checks historical accuracy of the speaker
- Sources: LIAR dataset (12,800+ politicians/statements)
- **Scoring:**
  - Known reliable speaker (e.g., NASA, PolitiFact) → 0.7-1.0
  - Unknown speaker → 0.35 (reduced)
  - Unknown to system → 0.40 (slightly below neutral)

#### Layer 4: External Verification
- **Google Fact Check API:** Searches for human-verified fact-checks
- **RSS Feeds:** PolitiFact + Google News for related articles
- **Semantic similarity:** Uses sentence-transformers to find related fact-checks
- Combines scores: Fact-check (75%) + RSS (25%)

### Step 3: Score Calibration

The system intelligently balances conflicting signals:

```
IF NLP confidence > 0.90:
    - Trust NLP unless external sources VERY strongly contradict (score ≤ 0.15)
    - NLP weight: 50%
    
ELIF Major disagreement between NLP and external sources:
    - Trust external sources more
    - NLP weight: 30%
    
ELSE:
    - Balanced weighting
    - NLP weight: 45%
```

### Step 4: Final Score Calculation

```
Credibility Score = (
    (NLP_Confidence × NLP_Weight) +
    (Sentiment_Factor × 0.10) +
    (Speaker_Reliability × 0.10) +
    (External_Verification × 0.50)
) × 100
```

**Classification:**
- **0-40:** FAKE → Action: BLOCK
- **41-70:** UNCERTAIN → Action: FLAG
- **71-100:** REAL → Action: MONITOR

### Step 5: Propagation Risk Modeling
- Creates a network graph simulating how misinformation spreads
- Uses SIR (Susceptible-Infected-Recovered) model
- Calculates:
  - Reproduction number (R₀)
  - Peak infection
  - Top spreaders
  - Virality risk (High/Medium/Low)

---

## 3. EXAMPLE ANALYSIS WALKTHROUGH

### Example 1: Conspiracy Theory
**Input:** "COVID vaccines contain microchips"  
**Speaker:** Unknown

**Analysis:**
1. **BERT:** 99.7% confidence it's REAL
2. **Conspiracy Detection:** 2 keywords matched → -30% penalty → 49.7%
3. **Length:** 4 words → -20% penalty → 29.7% (capped at 49.7% - 0.20 = 29.7%)
4. **Sentiment:** Neutral (0.0) → no penalty
5. **Speaker:** Unknown → 0.35 reliability
6. **External Verification:**
   - FactCheck.org: 5 claims, all rated "False" → score 0.0
   - RSS: Related articles debunking the claim → low similarity
7. **Final Score:** ~36/100 → **FAKE** (BLOCK)

**Why it works:** The conspiracy keyword detection and external fact-checks override the BERT model's initial classification.

### Example 2: Factual Statement
**Input:** "China is the most populated country in the world"  
**Speaker:** Unknown

**Analysis:**
1. **BERT:** 99.9% confidence it's REAL
2. **No conspiracy keywords** → no penalty
3. **Length:** 8 words → -10% penalty → 89.9%
4. **Sentiment:** Neutral → no penalty
5. **Speaker:** Unknown → 0.35 reliability
6. **External Verification:** No direct fact-checks found → neutral 0.5
7. **Final Score:** ~80/100 → **REAL** (Monitor)

**Why it's classified as TRUE:** This is factually correct (China has been #1 for decades, India only surpassed in 2023). The high NLP confidence outweighs the unknown speaker penalty.

### Example 3: Political Claim
**Input:** "The economy bled $24 billion due to the government shutdown"  
**Speaker:** Sen. Jeanne Shaheen

**Analysis:**
1. **BERT:** High confidence REAL
2. **Speaker:** Sen. Jeanne Shaheen → Check LIAR database
   - Historical reliability: ~70% true/mostly-true statements
   - Score: 0.70
3. **External Verification:** PolitiFact fact-checks found
4. **Final Score:** ~75-85/100 → **REAL** (Monitor)

---

## 4. KEY INNOVATIONS TO HIGHLIGHT

### 1. **Adaptive NLP Trust**
- Doesn't blindly trust the AI model
- Adjusts weights based on external verification
- Prevents overfitting issues

### 2. **Conspiracy Detection**
- Keyword-based pre-penalty system
- Catches patterns humans recognize
- Example: "microchip" + "vaccine" = automatic skepticism

### 3. **Speaker Profiling**
- Uses real political data (LIAR dataset)
- Historical accuracy matters
- Unknown speakers get penalized

### 4. **Multi-Source Verification**
- Google Fact Check API (human-verified)
- PolitiFact RSS (structured ratings)
- Semantic similarity (finds related claims)
- All three work together

### 5. **Explainable AI**
- Shows contribution of each factor:
  - NLP: 50%
  - Sentiment: 10%
  - Speaker: 5%
  - Verification: 13.8%
- Calibration note explains reasoning

---

## 5. DATASETS & MODELS USED

### Training Data:
- **LIAR Dataset:** 12.8K+ political statements
  - 6-way labels: True, Mostly-True, Half-True, Barely-True, False, Pants-on-Fire
  - Speaker profiles with historical accuracy
  - Party affiliation, state, context

### Pre-trained Models:
- **BERT:** `mrm8488/bert-tiny-finetuned-fake-news-detection`
  - Fine-tuned on fake news detection
  - 41MB, runs on CPU
  - 2-class classification (REAL/FAKE)

- **Sentence-Transformers:** `all-MiniLM-L6-v2`
  - 384-dimensional embeddings
  - Semantic similarity for fact-check matching
  - 80MB model

### External APIs:
- **Google Fact Check Tools API**
  - Real-time fact-checks from major organizations
  - Publishers: FactCheck.org, PolitiFact, Washington Post, etc.
  
- **RSS Feeds:**
  - PolitiFact (by ruling: true, false, etc.)
  - Google News (related coverage)

---

## 6. DEMO SCRIPT FOR FACULTY

### Opening (30 seconds):
> "TARP is a multi-signal misinformation detection system. Unlike simple fact-checkers, it combines neural networks, sentiment analysis, speaker reliability, and external verification to provide a credibility score from 0-100."

### Demo 1: Conspiracy Theory (1 minute)
1. Input: "COVID vaccines contain microchips"
2. Speaker: Unknown
3. Click "INITIATE ANALYSIS"
4. **Point out:**
   - BERT initially says 99.7% Real
   - Conspiracy detection kicks in (-30%)
   - FactCheck.org finds 5 claims rated "False"
   - Final score: 36/100 → FAKE
5. **Key message:** "The system doesn't blindly trust AI. It recognizes conspiracy patterns and cross-references with human fact-checks."

### Demo 2: Political Statement (1 minute)
1. Input: "The economy bled $24 billion due to the government shutdown"
2. Speaker: Sen. Jeanne Shaheen
3. Click "INITIATE ANALYSIS"
4. **Point out:**
   - Speaker reliability: 0.70 (from LIAR database)
   - PolitiFact verification found
   - Final score: ~75-85/100 → REAL
5. **Key message:** "Speaker history matters. Known politicians with good track records get the benefit of the doubt."

### Demo 3: Unknown Speaker (1 minute)
1. Input: "China is the most populated country in the world"
2. Speaker: Unknown
3. Click "INITIATE ANALYSIS"
4. **Point out:**
   - High NLP confidence (89.9%)
   - Unknown speaker penalty (0.35)
   - No external fact-checks found
   - Final score: ~80/100 → REAL
5. **Key message:** "Even with unknown speakers, strong factual statements are recognized. But the score is slightly lower to show caution."

### Technical Deep Dive (2 minutes):
- Show the **Explainability** section
- Explain the 4 contributions (NLP, Sentiment, Speaker, Verification)
- Show the **Calibration Note** explaining why NLP was trusted/down-weighted
- Show the **Propagation Graph** - how misinformation spreads

---

## 7. LIMITATIONS & FUTURE WORK

### Current Limitations:
1. **BERT model bias:** Pre-trained on general fake news, not optimized for all domains
2. **API dependencies:** Google Fact Check API has rate limits
3. **Speaker database:** Only covers LIAR dataset politicians
4. **Real-time data:** RSS feeds may have delays

### Future Improvements:
1. **Fine-tune BERT** on LIAR dataset for better political statement detection
2. **Expand speaker database** with more organizations/experts
3. **Add image/video analysis** for multimodal misinformation
4. **Real-time social media monitoring** (Twitter/X, Facebook)
5. **Multilingual support** for non-English statements

---

## 8. TECHNICAL ARCHITECTURE

```
┌─────────────────────────────────────────────────────────┐
│                    USER INTERFACE                        │
│              (Gradio - Web UI)                           │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              PIPELINE ORCHESTRATOR                       │
│              (src/pipeline.py)                          │
└────────────────────┬────────────────────────────────────┘
                     │
         ┌───────────┼───────────┐
         │           │           │
         ▼           ▼           ▼
┌──────────────┐ ┌──────────┐ ┌──────────────┐
│  NLP Layer   │ │ Sentiment│ │   Speaker    │
│  (BERT)      │ │  Layer   │ │   Layer      │
│              │ │ (VADER)  │ │  (LIAR DB)   │
└──────┬───────┘ └────┬─────┘ └──────┬───────┘
       │              │              │
       └──────────────┼──────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│           EXTERNAL VERIFICATION LAYER                    │
│  ┌──────────────────┐    ┌─────────────────────────┐  │
│  │ Google Fact Check │    │   RSS + Semantic Search  │  │
│  │      API         │    │  (PolitiFact + News)     │  │
│  └──────────────────┘    └─────────────────────────┘  │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│            SCORE CALIBRATION ENGINE                      │
│  - Conflict resolution                                   │
│  - Weight adjustment                                     │
│  - Final credibility score (0-100)                       │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│         PROPAGATION RISK MODELING                        │
│  - Network graph generation                              │
│  - SIR epidemic simulation                               │
│  - Virality risk assessment                              │
└─────────────────────────────────────────────────────────┘
```

---

## 9. RUNNING THE PROJECT

### Using .venv (Virtual Environment):
```bash
# Activate virtual environment
.venv/bin/python app.py

# Or run tests
.venv/bin/python test_conspiracy_detection.py
```

### Access the UI:
- **Local:** http://127.0.0.1:7861
- **Features:**
  - Text input with speaker name
  - Model selection (BERT or Random Forest)
  - Real-time analysis
  - Propagation graph visualization
  - Fact-check verification table
  - Explainability breakdown

---

## 10. CONCLUSION

TARP demonstrates that **no single signal is sufficient** for misinformation detection. By combining:
- **Neural networks** (pattern recognition)
- **Sentiment analysis** (manipulation detection)
- **Speaker history** (trustworthiness)
- **Human fact-checks** (ground truth)

We achieve a more robust and explainable system. The adaptive calibration ensures that when signals conflict, the system makes intelligent trade-offs rather than blindly trusting one source.

**The key message:** AI-assisted fact-checking works best when multiple perspectives are combined with human expertise.

---

## Questions for Discussion:

1. How do we handle statements that are partially true?
2. Should unknown speakers always be penalized?
3. What if external fact-checks are wrong?
4. How do we balance speed vs. accuracy in real-time systems?
5. Can this approach scale to social media (thousands of posts per second)?

---

*Project by TARP Team | Truth Analysis & Recognition Pipeline v2.1*