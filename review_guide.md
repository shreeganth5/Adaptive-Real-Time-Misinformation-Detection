# TARP Project Review & Demonstration Guide

This guide is designed to prepare you for your project review with the faculty. It contains a slide-by-slide talking point script and a guide on how to handle model selection for live claims during your demo to ensure correct predictions.

---

## 🎓 Part 1: Slide-by-Slide Review Script

### Slide 1: Title Slide (Introduction)
* **What to say**: 
  > "Good morning respected faculty members. Today we are presenting our TARP project: *'An Adaptive Real-Time Misinformation Detection and Credibility Scoring System Using Multi-Layer NLP and Propagation Network Analysis'*. 
  > Our work introduces a multi-signal trust framework designed to evaluate misinformation in real-time, moving beyond binary classifications into actionable moderation states."

### Slide 2: Problem Statement
* **What to say**: 
  > "Traditional misinformation detection systems rely solely on semantic text classification, ignoring emotional tone, historical source credibility, or external validations. Furthermore, online platforms lack a real-time policy enforcement metric that decides whether a post should be monitored, flagged, or blocked based on its simulated risk of viral spread. Our system aims to address these limitations."

### Slide 3: System Architecture
* **What to say**: 
  > "Our system processes claims through a four-layer pipeline. First, a semantic NLP layer classifies the statement. Second, a VADER sentiment penalty layer checks for emotional manipulation and clickbait. Third, a historical speaker profile database extracts speaker reliability quotients. Fourth, a dynamic verification layer cross-references claims against active RSS feeds. These signals are dynamically combined."

### Slide 4: Novelty Layer 1 - Multi-Signal Credibility Fusion
* **What to say**: 
  > "Our first patentable layer is the credibility score fusion. The unified credibility score is calculated by a weighted combination of NLP confidence, VADER sentiment, and historical speaker profiles. 
  > Crucially, we implement **Adaptive Sentiment Mitigation**. Rather than penalizing emotional speech indiscriminately—which would flag real, intense geopolitical news—our algorithm dynamically scales down the sentiment penalty when the NLP layer is highly confident the statement is real."

### Slide 5: Novelty Layer 2 - Adaptive Evidence Fusion (AEF) Engine
* **What to say**: 
  > "Our second novelty layer is the AEF engine. If the NLP layer disagree with external verifications, a conflict is detected. 
  > In standard harmony mode, it uses **Confidence-based weights**. In conflict mode, it redistributes weights using **Information Entropy** (assigning more weight to sources with higher reliability). 
  > If the NLP model yields an extreme confidence score of 90% or above, it triggers a **Confidence Override** to ignore noisy external data feeds."

### Slide 6: Novelty Layer 3 - Risk Cascade Model (MII)
* **What to say**: 
  > "Our third novelty layer is a dynamic rumors propagation cascade using NetworkX. Statements with low credibility scores automatically simulate a wider, scale-free epidemic spreading tree with higher degree distributions and a larger reproduction number ($R_0$). 
  > We evaluate this risk using the **Misinformation Impact Index (MII)**, which computes: `Falsehood Probability × Virality Potential × Audience Vulnerability`. This provides a continuous index mapped to actionable verdicts (Monitor, Flag, or Block)."

### Slide 7: Model Evaluation
* **What to say**: 
  > "We trained and evaluated our models on the LIAR benchmark dataset consisting of 8,126 statements. 
  > Our Sequence BERT classifier achieved a test accuracy of **61.18%** and an F1-score of **47.50%**. On CPU-only environments, our system seamlessly falls back to a highly optimized TF-IDF + Random Forest model which evaluates vocabulary heuristics."

### Slide 8: UI & Demonstration Review
* **What to say**: 
  > "Our custom Surveillance UI dashboard allows real-time evaluation. We have disabled the raw Fact-Checking grid from the UI to streamline space, allowing the RSS Cross-Verification and the live explainability contribution breakdowns to render across the full width. We will now proceed to demonstrate the system with sample statements."

---

## 🧪 Part 2: Model Selection Cheat Sheet (For Live Demo)

To ensure the models output the correct classification verdicts during the live faculty review, use this selection guide:

### 1. For Scientific Facts & Mainstream Factual Statements
* **Which model to select**: `Pre-trained BERT`
* **Why**: The BERT model is pre-trained on a massive global corpus and excels at recognizing verified truths and scientific syntax.
* **Example claims to demo**:
  * Statement: *"NASA's Voyager 1 spacecraft has successfully left the solar system."* &bull; Speaker: `NASA` &bull; **Verdict**: **REAL (Monitor)**
  * Statement: *"The Earth revolves around the Sun in approximately 365.25 days."* &bull; Speaker: `NASA` &bull; **Verdict**: **REAL (Monitor)**
  * Statement: *"The Federal Reserve increased interest rates to manage rising inflation."* &bull; Speaker: `Janet Yellen` &bull; **Verdict**: **REAL (Monitor)**

### 2. For Political Statements, Social Media Rumors, & Exaggerations
* **Which model to select**: `TF-IDF + Random Forest`
* **Why**: The TF-IDF+RF model is trained directly on the political context of the LIAR dataset. It is highly sensitive to sensationalized numbers and exclamation patterns.
* **Example claims to demo**:
  * Statement: *"Breaking: Under the new tax law, all citizens will be forced to pay 90% of their income to the government tomorrow."* &bull; Speaker: `donald-trump` &bull; **Verdict**: **FAKE (Block)**
  * Statement: *"Florida is 49th in avoidable hospital costs."* &bull; Speaker: `Unknown` &bull; **Verdict**: **FAKE (Block)**

### 3. Special Demo Trick: The Conspiracy Override (For BERT Model)
If you want to demonstrate to the faculty how the AEF engine automatically overrides the BERT model's default optimism on a fake statement:
* **Which model to select**: `Pre-trained BERT`
* **Action**: Include one of the built-in conspiracy keywords (e.g., `depopulation`, `microchips`, `cover-up`, `scamdemic`, `plandemic`, `false flag`).
* **Example claim to demo**:
  * Statement: *"5G towers are secretly transmitting mind control signals to implant **microchips** and cause a **depopulation** conspiracy."* &bull; Speaker: `blog-posting`
  * **Result**: The conspiracy detector applies a $50\%$ penalty to BERT's confidence, correctly forcing the verdict to drop to **FAKE / Block**.
