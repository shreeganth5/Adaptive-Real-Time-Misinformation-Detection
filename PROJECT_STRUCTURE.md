# TARP - Project Structure & Refactoring Plan

## Current State Analysis

### ✅ Essential Files (KEEP)

**Core Application:**
- `app.py` - Main Gradio UI (727 lines)
- `src/pipeline.py` - Pipeline orchestrator
- `src/credibility.py` - Credibility scoring engine
- `src/adaptive_fusion.py` - **NEW: Patentable AEF engine**
- `src/nlp_model.py` - NLP model handling
- `src/propagation.py` - Network propagation analysis
- `src/data_loader.py` - Data loading & preprocessing
- `src/fact_check.py` - Fact-check integration
- `src/rss_verifier.py` - RSS verification
- `src/semantic_verifier.py` - Semantic similarity
- `src/__init__.py` - Package init

**Training & Setup:**
- `run_pipeline.py` - Model training pipeline (408 lines)
- `requirements.txt` - Dependencies
- `.env` - Environment configuration

**Data:**
- `liar_dataset/` - LIAR dataset (train/val/test TSVs)

**Documentation:**
- `PRODUCT.md` - Product documentation
- `PROJECT_EXPLANATION.md` - Project overview
- `PATENT_INNOVATION.md` - **NEW: Patent documentation**

**UI Assets:**
- `static/style.css` - Custom styling

---

### ❌ Unnecessary Files (REMOVE)

**One-time Scripts:**
- `fill_results.py` - One-time script to populate DOCX (46 lines)
  - **Reason**: Already executed, not needed for runtime
  - **Action**: DELETE

**Redundant Tests:**
- `test_conspiracy_detection.py` - Standalone test script (111 lines)
  - **Reason**: Testing can be done via app.py UI or run_pipeline.py
  - **Action**: DELETE or move to `tests/` if needed for CI/CD

**Large Files (Git LFS or ignore):**
- `Claude-Patent-topics-for-data-science-real-world-problems.pdf` - Reference PDF
  - **Reason**: Not needed for code execution
  - **Action**: Add to .gitignore
- `liar_dataset.zip` - Compressed dataset
  - **Reason**: Dataset already extracted in `liar_dataset/`
  - **Action**: Add to .gitignore

**Generated Files (Already in .gitignore):**
- `app.log` - Runtime logs
- `outputs/` - Generated visualizations and models

---

## Proposed Simplified Structure

```
TARP/
├── app.py                          # Main Gradio UI
├── run_pipeline.py                 # Training & evaluation pipeline
├── requirements.txt                # Python dependencies
├── .env                           # Environment variables
├── .gitignore                     # Git ignore rules
│
├── src/                           # Core source code
│   ├── __init__.py
│   ├── pipeline.py                # Main orchestrator
│   ├── credibility.py             # Credibility scoring
│   ├── adaptive_fusion.py         # ⭐ NOVEL: AEF engine
│   ├── nlp_model.py               # NLP classifiers
│   ├── propagation.py             # Network analysis
│   ├── data_loader.py             # Data preprocessing
│   ├── fact_check.py              # Fact-check API
│   ├── rss_verifier.py            # RSS verification
│   └── semantic_verifier.py       # Semantic similarity
│
├── static/
│   └── style.css                  # UI styling
│
├── liar_dataset/                  # LIAR benchmark dataset
│   ├── train.tsv
│   ├── valid.tsv
│   └── test.tsv
│
├── outputs/                       # Generated artifacts (gitignored)
│   ├── *.png                      # Visualizations
│   ├── *.pkl                      # Model artifacts
│   ├── *.md                       # Reports
│   └── fine_tuned_bert/           # Fine-tuned BERT model
│
└── docs/                          # Documentation (optional)
    ├── PRODUCT.md
    ├── PROJECT_EXPLANATION.md
    └── PATENT_INNOVATION.md
```

---

## Refactoring Actions

### 1. Delete Unnecessary Files
```bash
rm fill_results.py
rm test_conspiracy_detection.py
rm "Claude-Patent-topics-for-data-science-real-world-problems.pdf"
rm liar_dataset.zip
```

### 2. Update .gitignore (DONE)
- Added patterns for one-time scripts
- Added patterns for large files
- Added patterns for test files

### 3. Code Consolidation Opportunities

#### Option A: Merge test into run_pipeline.py
**Current**: Separate `test_conspiracy_detection.py`
**Proposed**: Add test function to `run_pipeline.py`

```python
# In run_pipeline.py, add:
def run_conspiracy_tests():
    """Test conspiracy theory detection."""
    # ... existing test code ...
```

**Benefit**: Single entry point for all operations

#### Option B: Create tests/ directory
**Proposed structure:**
```
tests/
├── __init__.py
├── test_credibility.py
├── test_adaptive_fusion.py
└── test_pipeline.py
```

**Benefit**: Better organization for CI/CD

### 4. Documentation Organization

**Current**: All docs in root directory
**Proposed**: Move to `docs/` folder

```bash
mkdir -p docs
mv PRODUCT.md docs/
mv PROJECT_EXPLANATION.md docs/
mv PATENT_INNOVATION.md docs/
```

**Benefit**: Cleaner root directory

---

## What Makes This Structure Better

### Before:
```
TARP/
├── app.py
├── fill_results.py              ❌ One-time script
├── test_conspiracy_detection.py ❌ Redundant test
├── run_pipeline.py
├── liar_dataset.zip             ❌ Large file (already extracted)
├── Claude-Patent-topics-....pdf ❌ Reference (not needed)
├── PRODUCT.md
├── PROJECT_EXPLANATION.md
├── PATENT_INNOVATION.md
├── src/
│   ├── credibility.py
│   ├── adaptive_fusion.py
│   └── ... (9 more files)
└── outputs/ (50+ generated files)
```

### After:
```
TARP/
├── app.py                       ✅ Clean entry point
├── run_pipeline.py              ✅ Training & testing
├── requirements.txt
├── .env
├── .gitignore
│
├── src/                         ✅ Organized source code
│   └── (10 modules)
│
├── static/
│   └── style.css
│
├── liar_dataset/                ✅ Data (no zip needed)
│
├── outputs/                     ✅ Generated (gitignored)
│
└── docs/                        ✅ Documentation
    └── (3 markdown files)
```

---

## Benefits of Refactoring

1. **Cleaner Root Directory**: Only essential files at top level
2. **No Redundancy**: Remove one-time scripts and duplicate tests
3. **Better Organization**: Documentation in dedicated folder
4. **Smaller Repo**: Remove large files that can be regenerated
5. **Easier Onboarding**: New developers understand structure faster
6. **Maintainability**: Clear separation of concerns

---

## Implementation Priority

### High Priority (Do First)
1. ✅ Delete `fill_results.py` (one-time use)
2. ✅ Delete `test_conspiracy_detection.py` (redundant)
3. ✅ Update `.gitignore` (DONE)
4. ✅ Add `PATENT_INNOVATION.md` (DONE)

### Medium Priority (Nice to Have)
5. Move documentation to `docs/` folder
6. Consolidate tests into `run_pipeline.py` or `tests/` folder

### Low Priority (Optional)
7. Create `tests/` directory for CI/CD
8. Add `Makefile` for common tasks
9. Add `docker-compose.yml` for containerization

---

## Next Steps

**Should I proceed with:**
1. **Delete the unnecessary files?** (fill_results.py, test_conspiracy_detection.py, PDF, zip)
2. **Move documentation to docs/ folder?**
3. **Consolidate test code into run_pipeline.py?**

Or would you prefer a different approach?