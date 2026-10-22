import os
import re
import time
import random
import functools
import gradio as gr
import pandas as pd
import feedparser
import requests
from urllib.parse import quote
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.font_manager as fm

from src.pipeline import analyze_news, load_pipeline_artifacts
from src.data_loader import prepare_pipeline_data

# ─── Global Cache ────────────────────────────────────────────────────
_FEED_CACHE = {'articles': [], 'last_fetch': 0}
FEED_TTL = 300  # seconds

# ─── Font Discovery ──────────────────────────────────────────────────
_FONT_SEARCH_PATHS = [
    os.path.expanduser("~/.local/share/fonts"),
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.fonts"),
]
_FONT_FAMILIES = ['monospace']
for _sp in _FONT_SEARCH_PATHS:
    if os.path.isdir(_sp):
        for _f in os.listdir(_sp):
            _lower = _f.lower()
            if any(_lower.endswith(ext) for ext in ('.ttf', '.otf', '.woff', '.woff2')):
                if 'mono' in _lower or 'code' in _lower or 'hack' in _lower or 'jet' in _lower or 'plex' in _lower:
                    _FONT_FAMILIES.append(_f.split('.')[0])

plt.rcParams['font.family'] = _FONT_FAMILIES

# ─── Feed Fetcher ─────────────────────────────────────────────────────
def fetch_google_news_rss(query="misinformation", max_items=15):
    now = time.time()
    if _FEED_CACHE['articles'] and (now - _FEED_CACHE['last_fetch'] < FEED_TTL):
        return _FEED_CACHE['articles']

    encoded_query = quote(query, safe='')
    feed_url = f"https://news.google.com/rss/search?q={encoded_query}"
    try:
        feed = feedparser.parse(feed_url)
    except Exception:
        _FEED_CACHE['articles'] = []
        _FEED_CACHE['last_fetch'] = now
        return []
    articles = []
    for entry in feed.entries[:max_items]:
        articles.append([
            entry.get('title', 'N/A'),
            entry.get('link', '#'),
            entry.get('published', 'N/A')
        ])
    _FEED_CACHE['articles'] = articles
    _FEED_CACHE['last_fetch'] = now
    return articles

def fetch_trending_topics():
    try:
        url = "https://news.google.com/rss/topics/CAAqJggKIiBDQkFTRWdvSUwyMHZNRFZxYUdjU0FuUm9HZ0pVU0NnQVAB"
        feed = feedparser.parse(url)
        trending = []
        for entry in feed.entries[:5]:
            trending.append(f"**{entry.get('title', 'N/A')}**")
        return "\n".join(trending) if trending else "No trending topics available"
    except Exception as e:
        print(f"[TARP] Trending topics fetch failed: {e}")
        return "Unable to fetch trending topics"

# ─── Custom CSS (external file) ──────────────────────────────────────
CSS_PATH = os.path.join(os.path.dirname(__file__), 'static', 'style.css')
with open(CSS_PATH, 'r') as f:
    custom_css = f.read()

# ─── System Banner ────────────────────────────────────────────────────
SYSTEM_BANNER_HTML = """
<div class="system-banner">
    <div class="banner-content">
        <div class="system-status">SYSTEM STATUS: <span class="status-active">ACTIVE</span></div>
        <h1 class="system-title">Real-time Misinformation Detection</h1>
        <p class="system-description">
            Neural misinformation detection &bull; Multi-signal credibility scoring &bull; Propagation risk modeling
        </p>
    </div>
</div>
"""

# ─── Input Panel ───────────────────────────────────────────────────────
INPUT_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot"></div>
    <span class="panel-label">INPUT TERMINAL</span>
</div>
"""

# ─── Output Panels ─────────────────────────────────────────────────────
CREDIBILITY_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-green"></div>
    <span class="panel-label">CREDIBILITY ANALYSIS</span>
</div>
"""

PROPAGATION_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-amber"></div>
    <span class="panel-label">PROPAGATION RISK</span>
</div>
"""

FEED_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-cyan"></div>
    <span class="panel-label">LIVE INTELLIGENCE FEED</span>
</div>
"""

METRICS_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-red"></div>
    <span class="panel-label">NETWORK METRICS</span>
</div>
"""

STATUS_LABEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-green"></div>
    <span class="panel-label">RECOMMENDED ACTION</span>
</div>
"""

EXPLAINABILITY_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-cyan"></div>
    <span class="panel-label">SCORE EXPLAINABILITY</span>
</div>
"""

FACT_CHECK_PANEL_HTML = """
<div class="panel-header">
    <div class="panel-dot dot-amber"></div>
    <span class="panel-label">FACT-CHECK VERIFICATION</span>
</div>
"""

# ─── Core Analysis Logic ──────────────────────────────────────────────
_MAX_TEXT_LEN = 50_000  # ~10k words

def _validate(text: str, speaker_name: str):
    if not text or not text.strip():
        return "No text provided. Enter text to analyze.", False
    if len(text) > _MAX_TEXT_LEN:
        return f"Text too long ({len(text)} chars, limit is {_MAX_TEXT_LEN}).", False
    # Strip HTML/XML tags to prevent injection and unexpected formatting
    text = re.sub(r'<[^>]+>', '', text)
    if speaker_name:
        if not re.match(r'^[A-Za-z0-9 .,\-'']+$', speaker_name):
            return "Invalid speaker name — use letters, numbers, spaces, and basic punctuation.", False
    return text, True

def classify_text(text, speaker_name, model_choice):
    validated_text, ok = _validate(text, speaker_name)
    if not ok:
        # validated_text holds the user-facing message
        empty = []
        return (
            None, validated_text, validated_text,
            "No data", "No data", "No data",
            None, None, None, empty, empty, "", ""
        )

    model_type = model_choice

    try:
        print(f"[TARP] Starting analysis with {model_type}...")
        start_time = time.time()
        results = analyze_news(text, speaker=speaker_name, model_type=model_type)
        end_time = time.time()
        print(f"[TARP] Analysis complete in {end_time - start_time:.2f}s")

        score = results['credibility_score']
        classification = results['classification']

        if classification == 'Real':
            verdict_color = "verdict-real"
        elif classification == 'Fake':
            verdict_color = "verdict-fake"
        else:
            verdict_color = "verdict-uncertain"

        verdict_html = f"""
        <div class="verdict-container {verdict_color}">
            <div class="verdict-label">CLASSIFICATION</div>
            <div class="verdict-score">{score:.1f}/100</div>
            <div class="verdict-status">{classification.upper()}</div>
        </div>
        """

        cred_display = f"""
        <div class="metric-block">
            <div class="metric-label">NLP Confidence (Real)</div>
            <div class="metric-value">{results['bert_confidence']:.3f}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Sentiment Compound</div>
            <div class="metric-value">{results['sentiment']:.3f}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Speaker Reliability</div>
            <div class="metric-value">{results['speaker_reliability']:.3f}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">RSS Verification Score</div>
            <div class="metric-value">{results.get('verification_score', 0.5):.3f}</div>
        </div>
        """

        rss_matches = results.get('rss_matches', [])
        rss_display = []
        for m in rss_matches:
            rss_display.append([
                m.get("source", ""),
                m.get("title", "")[:80],
                m.get("ruling", ""),
                f"{m.get('similarity', 0):.2f}",
                m.get("link", "")
            ])

        virality_risk = results['virality_risk']

        if virality_risk == "High":
            prop_color = "verdict-fake"
        elif virality_risk == "Low":
            prop_color = "verdict-real"
        else:
            prop_color = "verdict-uncertain"

        prop_display = f"""
        <div class="verdict-container {prop_color}">
            <div class="verdict-label">VIRALITY RISK</div>
            <div class="verdict-status">{virality_risk.upper()}</div>
        </div>
        """

        net_metrics_display = f"""
        <div class="metric-block">
            <div class="metric-label">Network Nodes</div>
            <div class="metric-value">{results['network_nodes']}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Network Edges</div>
            <div class="metric-value">{results['network_edges']}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Reproduction Number (R₀)</div>
            <div class="metric-value">{results.get('r0', 0):.2f}</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Peak Infection</div>
            <div class="metric-value">{results.get('peak_infected', 0)} nodes</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Infection Ratio</div>
            <div class="metric-value">{results.get('infection_ratio', 0)*100:.1f}%</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Top Spreaders</div>
            <div class="metric-value">{results['top_spreaders']}</div>
        </div>
        """

        speaker_name_display = results['speaker']
        recommended_action = results['recommended_action']
        graph_obj = results.get('graph_object')

        # Generate SIR dual-panel visualization
        plot_path = None
        if graph_obj is not None and graph_obj.number_of_nodes() > 0:
            plot_path = f"outputs/propagation_{hash(text) % 10000}.png"
            from src.propagation import visualize_propagation_graph
            visualize_propagation_graph(graph_obj, virality_risk, plot_path)

        feed_articles = fetch_google_news_rss(query=text[:50])
        trending = fetch_trending_topics()

        # ── Explainability breakdown ──────────────────────────────
        expl = results.get('explainability', {})
        explainability_html = f"""
        <div class="metric-block">
            <div class="metric-label">NLP Contribution</div>
            <div class="metric-value">{expl.get('nlp_contribution', 0):.1f}%</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Sentiment Contribution</div>
            <div class="metric-value">{expl.get('sentiment_contribution', 0):.1f}%</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Speaker Contribution</div>
            <div class="metric-value">{expl.get('speaker_contribution', 0):.1f}%</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Verification Contribution</div>
            <div class="metric-value">{expl.get('verification_contribution', 0):.1f}% <span style="color:var(--text-muted);font-size:0.75rem;">({expl.get('verification_source', 'N/A')})</span></div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Calibration</div>
            <div class="metric-value" style="color:var(--accent-cyan);font-size:0.8rem;">{expl.get('calibration_note', 'N/A')}</div>
        </div>
        """

        # ── Fact-check claims ─────────────────────────────────────
        from src.fact_check import format_fact_check_display
        fact_check_claims = results.get('fact_check_claims', [])
        fact_check_summary = results.get('fact_check_summary', '')
        fact_check_display = format_fact_check_display(fact_check_claims)
        
        # Convert list of dicts to list of lists for Gradio Dataframe
        if fact_check_display:
            fact_check_rows = [[
                row.get('Publisher', ''),
                row.get('Rating', ''),
                row.get('Claim', ''),
                row.get('Score', ''),
                row.get('URL', '')
            ] for row in fact_check_display]
        else:
            fact_check_rows = []
        
        if fact_check_display:
            fact_check_html = f"""
            <div class="metric-block">
                <div class="metric-label">{fact_check_summary}</div>
            </div>
            """
        else:
            fact_check_html = f"""
            <div class="metric-block">
                <div class="metric-label">{fact_check_summary}</div>
            </div>
            """

        # ── Novel: Adaptive Fusion display ────────────────────────
        fusion_data = results.get('adaptive_fusion', {})
        conflict_detected = results.get('conflict_detected', False)
        conflict_intensity = results.get('conflict_intensity', 0.0)
        resolution_method = results.get('resolution_method', 'N/A')
        
        # Conflict status with visual indicator
        conflict_status_color = "var(--accent-red)" if conflict_detected else "var(--accent-green)"
        conflict_status_text = "⚠️ CONFLICT DETECTED" if conflict_detected else "✅ HARMONY"
        
        fusion_html = f"""
        <div class="fusion-container">
            <div class="fusion-header">
                <div class="fusion-status" style="background: {conflict_status_color}20; border-left: 3px solid {conflict_status_color};">
                    <div class="fusion-status-label">EVIDENCE STATUS</div>
                    <div class="fusion-status-value" style="color: {conflict_status_color}">{conflict_status_text}</div>
                    <div class="fusion-status-detail">Intensity: {conflict_intensity:.3f}</div>
                </div>
            </div>
            
            <div class="fusion-grid">
                <div class="fusion-card">
                    <div class="fusion-card-label">Resolution Method</div>
                    <div class="fusion-card-value" style="color: var(--accent-cyan);">{resolution_method.replace('_', ' ').title()}</div>
                </div>
                <div class="fusion-card">
                    <div class="fusion-card-label">Base Truth Score</div>
                    <div class="fusion-card-value">{fusion_data.get('base_truth_score', 0):.3f}</div>
                </div>
                <div class="fusion-card">
                    <div class="fusion-card-label">Propagation Impact</div>
                    <div class="fusion-card-value">{results.get('propagation_impact', 0):.3f}</div>
                </div>
            </div>
        """
        
        # Get source weights with visual bars
        source_weights = fusion_data.get('explainability', {}).get('source_weights', {})
        if source_weights:
            fusion_html += '<div class="weights-section"><div class="weights-title">SOURCE WEIGHT DISTRIBUTION</div>'
            for source, weight in sorted(source_weights.items(), key=lambda x: x[1], reverse=True):
                bar_width = int(weight * 100)
                fusion_html += f"""
                <div class="weight-item">
                    <div class="weight-header">
                        <span class="weight-source">{source}</span>
                        <span class="weight-value">{weight:.3f}</span>
                    </div>
                    <div class="weight-bar-container">
                        <div class="weight-bar" style="width: {bar_width}%;"></div>
                    </div>
                </div>
                """
            fusion_html += '</div>'
        
        fusion_html += '</div>'

        # ── Novel: Misinformation Impact Index display ─────────────
        mii_data = results.get('mii', {})
        mii_score = mii_data.get('mii_score', 0)
        impact_level = mii_data.get('impact_level', 'LOW')
        mii_action = mii_data.get('recommended_action', 'ROUTINE MONITORING')
        
        impact_color_map = {
            'CRITICAL': 'var(--accent-red)',
            'HIGH': '#ffaa00',
            'MODERATE': 'var(--accent-cyan)',
            'LOW': 'var(--accent-green)'
        }
        impact_color = impact_color_map.get(impact_level, 'var(--text-muted)')
        impact_emoji = {
            'CRITICAL': '🔴',
            'HIGH': '🟠',
            'MODERATE': '🟡',
            'LOW': '🟢'
        }.get(impact_level, '⚪')
        
        mii_html = f"""
        <div class="mii-container">
            <div class="mii-header" style="background: {impact_color}15; border-top: 2px solid {impact_color};">
                <div class="mii-title">MISINFORMATION IMPACT INDEX</div>
                <div class="mii-score-display">
                    <div class="mii-score-value">{mii_score:.3f}</div>
                    <div class="mii-level-badge" style="background: {impact_color}30; color: {impact_color}; border: 1px solid {impact_color};">
                        {impact_emoji} {impact_level}
                    </div>
                </div>
            </div>
            
            <div class="mii-grid">
                <div class="mii-factor">
                    <div class="mii-factor-label">Falsehood Probability</div>
                    <div class="mii-factor-bar-container">
                        <div class="mii-factor-bar" style="width: {mii_data.get('falsehood_probability', 0) * 100}%; background: var(--accent-red);"></div>
                    </div>
                    <div class="mii-factor-value">{mii_data.get('falsehood_probability', 0):.3f}</div>
                </div>
                <div class="mii-factor">
                    <div class="mii-factor-label">Virality Potential</div>
                    <div class="mii-factor-bar-container">
                        <div class="mii-factor-bar" style="width: {mii_data.get('virality_potential', 0) * 100}%; background: #ffaa00;"></div>
                    </div>
                    <div class="mii-factor-value">{mii_data.get('virality_potential', 0):.3f}</div>
                </div>
                <div class="mii-factor">
                    <div class="mii-factor-label">Audience Vulnerability</div>
                    <div class="mii-factor-bar-container">
                        <div class="mii-factor-bar" style="width: {mii_data.get('audience_vulnerability', 0) * 100}%; background: var(--accent-cyan);"></div>
                    </div>
                    <div class="mii-factor-value">{mii_data.get('audience_vulnerability', 0):.3f}</div>
                </div>
            </div>
            
            <div class="mii-action" style="background: {impact_color}20; border-left: 3px solid {impact_color};">
                <div class="mii-action-label">RECOMMENDED ACTION</div>
                <div class="mii-action-value" style="color: {impact_color}">{mii_action}</div>
            </div>
        </div>
        """

        return (
            plot_path,
            verdict_html,
            cred_display,
            prop_display,
            net_metrics_display,
            f"{speaker_name_display}",
            f"**ACTION:** {recommended_action}",
            feed_articles,
            trending,
            rss_display,
            explainability_html,
            fact_check_rows,
            fusion_html,
            mii_html
        )

    except Exception as e:
        print(f"[TARP] Error during analysis: {e}")
        import traceback
        traceback.print_exc()

        error_html = f"""
        <div class="verdict-container verdict-fake">
            <div class="verdict-label">SYSTEM ERROR</div>
            <div class="verdict-status">ANALYSIS FAILED</div>
        </div>
        <div class="metric-block">
            <div class="metric-label">Error Details</div>
            <div class="metric-value" style="color: var(--accent-red); font-size: 0.8rem; word-break: break-all;">{str(e)[:200]}</div>
        </div>
        """
        error_explainability = "<div class=\"metric-block\"><div class=\"metric-label\">Error during analysis</div></div>"
        error_fusion = "<div class=\"metric-block\"><div class=\"metric-label\">Fusion engine error</div></div>"
        error_mii = "<div class=\"metric-block\"><div class=\"metric-label\">MII calculation error</div></div>"
        return (
            None, error_html, "Error during analysis", "Error", "Error",
            "Error", "Analysis failed. Check logs.", [], "Error fetching topics", [],
            [], error_explainability, error_fusion, error_mii
        )

# ─── Graph Plotting ───────────────────────────────────────────────────
def generate_network_plot(G, risk_level):
    fig, ax = plt.subplots(figsize=(6, 4), facecolor='#111820')
    ax.set_facecolor('#111820')

    virality_map = {"High": "#ff3366", "Medium": "#ffaa00", "Low": "#00ff88"}
    color = virality_map.get(risk_level, "#00ff88")

    pos = nx.spring_layout(G, seed=42, k=0.5)
    node_sizes = [G.in_degree(n) * 80 + 30 for n in G.nodes()]
    node_colors = [color if G.in_degree(n) > 2 else '#6a8a9e' for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color='#1e2d3d', ax=ax, arrows=True, arrowsize=8)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.8, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6, font_color='#c5d1de', font_family='monospace', ax=ax)

    ax.set_title("Propagation Cascade", color='#00ff88', fontsize=10, fontfamily='monospace', pad=10)
    ax.axis('off')
    plt.tight_layout()

    path = "temp_network_plot.png"
    fig.savefig(path, dpi=120, bbox_inches='tight', facecolor='#111820')
    plt.close(fig)
    return path

# ─── Demo Examples ─────────────────────────────────────────────────────
ALL_DEMO_EXAMPLES = [
    # True / Mostly-True claims
    ["Says the Annies List political group supports third-trimester abortions on demand.", "PolitiFact", "Pre-trained BERT"],
    ["The United States has the highest corporate tax rate in the free world.", "Sen. Ted Cruz", "Pre-trained BERT"],
    ["Almost 100,000 people left Puerto Rico last year.", "Rep. Jennifer Gonzalez", "Pre-trained BERT"],
    ["We just had the best year for the auto industry in America in history.", "President Obama", "Pre-trained BERT"],
    ["Youth unemployment in minority communities is about 40 to 45 percent.", "Rep. Barbara Lee", "Pre-trained BERT"],
    ["The economy bled $24 billion due to the government shutdown.", "Sen. Jeanne Shaheen", "Pre-trained BERT"],
    ["Hate crimes against American Muslims and mosques have tripled after Paris and San Bernardino.", "Rep. Keith Ellison", "Pre-trained BERT"],
    ["The Chicago Bears have had more starting quarterbacks in the last 10 years than the total number of tenured faculty fired during the last two decades.", "PolitiFact", "Pre-trained BERT"],
    # False / Pants-on-Fire claims
    ["Health care reform legislation is likely to mandate free sex change surgeries.", "Unknown/Anonymous", "Pre-trained BERT"],
    ["ISIS supporter tweeted at 10:34 a.m. Shooting began at 10:45 a.m. in Chattanooga, Tenn.", "Unknown/Anonymous", "Pre-trained BERT"],
    ["Women and men both are making less when you adjust for inflation than when John Kitzhaber was first elected governor.", "Rep. Kurt Schrader", "Pre-trained BERT"],
    ["Says Mitt Romney wants to get rid of Planned Parenthood.", "Planned Parenthood Action Fund", "Pre-trained BERT"],
    ["When Mitt Romney was governor of Massachusetts, we didnt just slow the rate of growth of our government, we actually cut it.", "Sen. John Kerry", "Pre-trained BERT"],
    ["Breaking: Major earthquake of magnitude 9.5 expected to hit California tomorrow at 3 PM. Government officials are urging immediate evacuation.", "Unknown/Anonymous", "Pre-trained BERT"],
    ["I dont know who Jonathan Gruber is.", "President Obama", "Pre-trained BERT"],
    ["Scientists confirm that the Earth is approximately 4.5 billion years old based on radiometric dating of meteorite material.", "NASA", "Pre-trained BERT"],
    # Half-True / Barely-True claims
    ["When did the decline of coal start? It started when natural gas took off that started to begin in Bushs administration.", "Sen. Joe Manchin", "Pre-trained BERT"],
    ["Since 2000, nearly 12 million Americans have slipped out of the middle class and into poverty.", "Rep. Barbara Lee", "Pre-trained BERT"],
    ["In this last election in November, 63 percent of the American people chose not to vote.", "Sen. Bernie Sanders", "Pre-trained BERT"],
    ["Says Scott Walker favors cutting up to 350,000 families and children off health care.", "Mary Burke", "Pre-trained BERT"],
    ["Jim Dunnam has not lived in the district he represents for years now.", "Unknown/Anonymous", "Pre-trained BERT"],
    ["Most of the Affordable Care Act has already in some sense been waived or otherwise suspended.", "Sen. Marco Rubio", "Pre-trained BERT"],
    ["U.S. Rep. Ron Kind and his fellow Democrats went on a spending spree and now their credit card is maxed out", "Unknown/Anonymous", "Pre-trained BERT"],
    # Modern / relatable claims
    ["The unemployment rate decreased by 2.3% in the last quarter according to the Bureau of Labor Statistics report.", "Department of Labor", "Pre-trained BERT"],
    ["Social media companies make more money from advertising than from selling user data directly.", "Tech Policy Analyst", "Pre-trained BERT"],
    ["The average American household carries over $10,000 in credit card debt.", "Financial Times", "Pre-trained BERT"],
    ["Electric vehicles produce zero emissions over their entire lifecycle.", "EV Manufacturer", "Pre-trained BERT"],
    ["The federal government spent more on interest payments than on defense last year.", "Congressional Budget Office", "Pre-trained BERT"],
]

def refresh_examples(n=3):
    """Return n random examples from the pool."""
    return random.sample(ALL_DEMO_EXAMPLES, n)

# ─── Build Gradio Interface ────────────────────────────────────────────
THEME = gr.themes.Base(
    primary_hue="emerald",
    secondary_hue="slate",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("JetBrains Mono"),
    font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
).set(
    body_background_fill="#0a0e14",
    body_background_fill_dark="#0a0e14",
    block_background_fill="#111820",
    block_background_fill_dark="#111820",
    block_border_color="#1e2d3d",
    block_border_color_dark="#1e2d3d",
    block_label_text_color="#6a8a9e",
    block_title_text_color="#c5d1de",
    input_background_fill="#0d1117",
    input_background_fill_dark="#0d1117",
    button_secondary_background_fill="#1a2230",
    button_secondary_border_color="#1e2d3d",
    button_secondary_text_color="#6a8a9e",
    color_accent="#00ff88",
    body_text_color="#c5d1de",
    body_text_color_subdued="#6a8a9e",
)

with gr.Blocks(
    title="Real-time Misinformation Detection",
    analytics_enabled=False,
    css=custom_css,
    theme=THEME,
) as demo:
    demo.loaded = True

    # ── System Banner ────────────────────────────────────────────────
    gr.HTML(SYSTEM_BANNER_HTML)

    with gr.Row(equal_height=True):
        # ── Left Column: Input Terminal ──────────────────────────────
        with gr.Column(scale=1, min_width=360):
            gr.HTML(INPUT_PANEL_HTML)

            input_text = gr.Textbox(
                label="Statement",
                placeholder="Enter statement to analyze...",
                lines=4,
                max_lines=10,
                elem_classes=["input-field"]
            )

            with gr.Row():
                speaker_name = gr.Textbox(
                    label="Speaker",
                    placeholder="Name or organization...",
                    elem_classes=["input-field"]
                )
                model_choice = gr.Radio(
                    choices=["Pre-trained BERT", "TF-IDF + Random Forest"],
                    value="Pre-trained BERT",
                    label="Model",
                    elem_classes=["input-field"]
                )

            submit_btn = gr.Button(
                "INITIATE ANALYSIS",
                variant="primary",
                elem_classes=["btn-primary"]
            )

            gr.HTML(STATUS_LABEL_HTML)
            action_output = gr.Markdown(
                value="Awaiting analysis...",
                elem_classes=["metric-text"]
            )

            # Demo section
            gr.Markdown("""
            <div class="metric-block">
                <div class="metric-label">Demo Inputs</div>
            </div>
            """)
            gr.Examples(
                examples=refresh_examples(),
                inputs=[input_text, speaker_name, model_choice],
                label=None
            )
            # Removed redundant refresh_display - Examples component above already handles this

        # ── Right Column: Dashboard (stacked panels, no tabs) ───────
        with gr.Column(scale=2, min_width=600):

            # ── Credibility Panel ───────────────────────────────────
            gr.HTML(CREDIBILITY_PANEL_HTML)
            verdict_output = gr.HTML(
                value="""
                <div class="verdict-container verdict-uncertain">
                    <div class="verdict-label">CLASSIFICATION</div>
                    <div class="verdict-score">--</div>
                    <div class="verdict-status">AWAITING INPUT</div>
                </div>
                """
            )
            cred_output = gr.HTML(
                value="""
                <div class="metric-block">
                    <div class="metric-label">NLP Confidence (Real)</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Sentiment Compound</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Speaker Reliability</div>
                    <div class="metric-value">--</div>
                </div>
                """
            )

            # ── Propagation Panel ───────────────────────────────────
            gr.HTML(PROPAGATION_PANEL_HTML)
            propagation_output = gr.HTML(
                value="""
                <div class="verdict-container verdict-uncertain">
                    <div class="verdict-label">VIRALITY RISK</div>
                    <div class="verdict-status">AWAITING INPUT</div>
                </div>
                """
            )
            graph_output = gr.Image(
                label="Propagation Network",
                type="filepath",
                height=400
            )

            # ── Network Metrics Panel ───────────────────────────────
            gr.HTML(METRICS_PANEL_HTML)
            net_output = gr.HTML(
                value="""
                <div class="metric-block">
                    <div class="metric-label">Network Nodes</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Network Edges</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Reproduction Number (R₀)</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Peak Infection</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Infection Ratio</div>
                    <div class="metric-value">--</div>
                </div>
                <div class="metric-block">
                    <div class="metric-label">Top Spreaders</div>
                    <div class="metric-value">--</div>
                </div>
                """
            )
            speaker_output = gr.Markdown(
                value="Speaker: --",
                elem_classes=["metric-text"]
            )

            # ── RSS Verification Panel ──────────────────────────────
            gr.Markdown("### RSS Cross-Verification")
            rss_output = gr.Dataframe(
                headers=["Source", "Title", "Ruling", "Similarity", "Link"],
                label=None,
                interactive=False,
                wrap=True,
                elem_classes=["metric-text"]
            )

            # ── Explainability Panel ───────────────────────────────
            gr.HTML(EXPLAINABILITY_PANEL_HTML)
            explainability_output = gr.HTML(
                value="<div class=\"metric-block\"><div class=\"metric-label\">Awaiting analysis...</div></div>",
                elem_classes=["metric-text"]
            )
            
            # ── Novel: Adaptive Fusion Panel ──────────────────────
            gr.HTML("""
            <div class="panel-header">
                <div class="panel-dot dot-cyan"></div>
                <span class="panel-label">ADAPTIVE EVIDENCE FUSION</span>
            </div>
            """)
            fusion_output = gr.HTML(
                value="<div class=\"metric-block\"><div class=\"metric-label\">Awaiting analysis...</div></div>",
                elem_classes=["metric-text"]
            )
            
            # ── Novel: Misinformation Impact Index ─────────────────
            gr.HTML("""
            <div class="panel-header">
                <div class="panel-dot dot-red"></div>
                <span class="panel-label">MISINFORMATION IMPACT INDEX (MII)</span>
            </div>
            """)
            mii_output = gr.HTML(
                value="<div class=\"metric-block\"><div class=\"metric-label\">Awaiting analysis...</div></div>",
                elem_classes=["metric-text"]
            )

            # ── Fact-Check Panel (Hidden to clean up UI) ─────────
            # gr.HTML(FACT_CHECK_PANEL_HTML)
            fact_check_output = gr.Dataframe(
                headers=["Publisher", "Rating", "Claim", "Score", "URL"],
                label=None,
                interactive=False,
                wrap=True,
                elem_classes=["metric-text"],
                visible=False
            )

            # ── Intelligence Feed Panel ─────────────────────────────
            gr.HTML(FEED_PANEL_HTML)
            feed_output = gr.Dataframe(
                headers=["Title", "Link", "Published"],
                label=None,
                interactive=False,
                wrap=True,
                elem_classes=["metric-text"]
            )
            gr.Markdown("### Trending Topics")
            trending_output = gr.Markdown(
                value="Loading trending topics...",
                elem_classes=["metric-text"]
            )

    # ── Event Binding ────────────────────────────────────────────────
    submit_btn.click(
        fn=classify_text,
        inputs=[input_text, speaker_name, model_choice],
        outputs=[
            graph_output,
            verdict_output,
            cred_output,
            propagation_output,
            net_output,
            speaker_output,
            action_output,
            feed_output,
            trending_output,
            rss_output,
            explainability_output,
            fact_check_output,
            fusion_output,
            mii_output,
        ]
    )

    input_text.submit(
        fn=classify_text,
        inputs=[input_text, speaker_name, model_choice],
        outputs=[
            graph_output,
            verdict_output,
            cred_output,
            propagation_output,
            net_output,
            speaker_output,
            action_output,
            feed_output,
            trending_output,
            rss_output,
            explainability_output,
            fact_check_output,
            fusion_output,
            mii_output,
        ]
    )


# ─── Launch ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("TARP - Truth Analysis & Recognition Pipeline v2.1")
    print("Surveillance Terminal UI Mode")
    print("=" * 60)

    print("\n[TARP] Initializing pipeline artifacts...")
    try:
        load_pipeline_artifacts('outputs')
        print("[TARP] Pipeline ready.")
    except FileNotFoundError as e:
        print(f"[TARP] WARNING: {e}")
        print("[TARP] Please run 'run_pipeline.py' first to train models.")

    # Eagerly load semantic model so first request isn't slow
    try:
        from src.semantic_verifier import warm_up, is_available as _sem_ready
        if _sem_ready():
            cache = warm_up()
            print(f"[TARP] Semantic model loaded ({cache})")
        else:
            print("[TARP] Semantic verifier unavailable — using keyword fallback")
    except Exception as e:
        print(f"[TARP] Semantic model load failed: {e}")
        print("[TARP] Falling back to keyword-based verification")

    print("\n[TARP] Launching interface...")
    demo.launch(server_name="127.0.0.1", server_port=7862, share=False)
