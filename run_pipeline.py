import os
import sys
import pandas as pd
import numpy as np
import sklearn
import nltk
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gradio as gr

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import prepare_pipeline_data, clean_text
from src.nlp_model import train_classifier, evaluate_classifier, save_model_artifacts, train_bert_classifier, evaluate_bert_classifier
from src.credibility import calculate_credibility_score
from src.propagation import generate_propagation_graph, calculate_network_metrics, visualize_propagation_graph
from src.pipeline import analyze_news

def print_header(title):
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80 + "\n")

def run_step_1():
    print_header("STEP 1: Environment Setup")
    print(f"Python Version:       {sys.version}")
    print(f"pandas Version:       {pd.__version__}")
    print(f"numpy Version:        {np.__version__}")
    print(f"scikit-learn Version: {sklearn.__version__}")
    print(f"nltk Version:         {nltk.__version__}")
    print(f"networkx Version:     {nx.__version__}")
    print(f"matplotlib Version:   {matplotlib.__version__}")
    print(f"gradio Version:       {gr.__version__}")
    print("Environment setup is fully verified.")

def run_step_2_and_3(data_dir):
    print_header("STEP 2 & 3: Data Loading, EDA, & Text Preprocessing")
    
    # Load and preprocess data
    df_train, df_val, df_test, speaker_profiles = prepare_pipeline_data(data_dir)
    
    print(f"\nDataset Splits:")
    print(f"Training set:   {df_train.shape[0]} statements, {df_train.shape[1]} columns")
    print(f"Validation set: {df_val.shape[0]} statements, {df_val.shape[1]} columns")
    print(f"Testing set:    {df_test.shape[0]} statements, {df_test.shape[1]} columns")
    
    print("\nLabel Columns in Dataset:")
    print(df_train['label'].value_counts())
    
    print("\nBinary Mapped Label Distribution (Training):")
    label_counts = df_train['binary_label'].value_counts()
    print(f"Fake (0): {label_counts.get(0, 0)} statements")
    print(f"Real (1): {label_counts.get(1, 0)} statements")
    
    # 5 Sample Rows
    print("\nShowing 5 Sample Rows from Training Set:")
    samples = df_train[['id', 'label', 'binary_label', 'speaker', 'statement']].head(5)
    for idx, row in samples.iterrows():
        print(f"[{row['id']}] Label: {row['label']} (Binary: {row['binary_label']}) | Speaker: {row['speaker']}")
        print(f"Statement: \"{row['statement']}\"\n")
        
    # Plot class balance chart (fake vs real count)
    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(6, 4))
    colors = ['#FF7043', '#4CAF50']
    bars = plt.bar(['Fake (0)', 'Real (1)'], [label_counts.get(0, 0), label_counts.get(1, 0)], color=colors, edgecolor='grey', width=0.6)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 100, f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
    plt.title('Class Balance (Fake vs Real Count) in Training Set', fontsize=12, fontweight='bold', pad=10)
    plt.ylabel('Statement Count')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('outputs/class_balance.png', dpi=150)
    plt.close()
    print("Class balance chart saved to outputs/class_balance.png")
    
    return df_train, df_val, df_test, speaker_profiles

def run_step_4(df_train, df_val, df_test, speaker_profiles):
    print_header("STEP 4: NLP Classification Model Training")
    
    # 1. Train Fallback Random Forest Model
    print("Training TF-IDF + Random Forest Fallback Classifier...")
    model, vectorizer = train_classifier(df_train, n_estimators=100)
    rf_metrics = evaluate_classifier(model, vectorizer, df_test)
    
    # Save Random Forest artifacts
    save_model_artifacts(model, vectorizer, speaker_profiles, 'outputs')
    
    # 2. Fine-tune BERT on GPU
    try:
        import torch
        if torch.cuda.is_available():
            print("\nCUDA-enabled GPU detected! Fine-tuning BERT-Tiny on LIAR dataset...")
            train_bert_classifier(df_train, df_val, 'outputs', epochs=3, batch_size=32)
            bert_metrics = evaluate_bert_classifier('outputs', df_test)
            print("BERT Fine-Tuning and Evaluation Completed Successfully.")
            # Use BERT metrics for the final dashboard output
            metrics = bert_metrics
        else:
            print("\nCUDA GPU not active or torch built without CUDA. Skipping BERT fine-tuning (using RF fallback metrics).")
            metrics = rf_metrics
    except Exception as e:
        print(f"\nBERT fine-tuning failed or skipped: {e}. Using Random Forest fallback metrics.")
        metrics = rf_metrics
        
    return model, vectorizer, metrics

def run_step_5_and_6(model, vectorizer, speaker_profiles):
    print_header("STEP 5 & 6: Credibility Scoring and Propagation Simulation")
    
    # 5 Example statements (diverse)
    test_inputs = [
        {"text": "The government is secretly installing microchips in vaccine vials to track citizens.", "speaker": "blog-posting"},
        {"text": "NASA's Voyager 1 spacecraft has successfully left the solar system and is transmitting data from interstellar space.", "speaker": "nasa-science"},
        {"text": "Under the new tax law, middle-class families will pay double the taxes they paid last year.", "speaker": "donald-trump"},
        {"text": "The state unemployment rate dropped to 3.8% this month, the lowest level in over a decade.", "speaker": "barack-obama"},
        {"text": "Water boils at a higher temperature at high altitudes due to atmospheric pressure increases.", "speaker": "anonymous"}
    ]
    
    print("Testing Credibility Scores on 5 Example Inputs:")
    for idx, item in enumerate(test_inputs):
        score_res = calculate_credibility_score(
            item['text'], model, vectorizer, speaker_profiles, item['speaker']
        )
        print(f"\nExample {idx + 1}:")
        print(f"Text:    \"{item['text']}\"")
        print(f"Speaker: {item['speaker']}")
        print(f"NLP Real Conf:   {score_res['bert_confidence'] * 100:.2f}%")
        print(f"VADER Compound:  {score_res['sentiment_compound']:.4f} (Manipulation Penalty: {abs(score_res['sentiment_compound']):.4f})")
        print(f"Speaker Reliability: {score_res['speaker_reliability'] * 100:.2f}%")
        print(f"--> Combined Credibility Score: {score_res['credibility_score']}/100 ({score_res['classification']})")
        print(f"--> Recommended Action:         {score_res['recommended_action']}")
        
    print("\n" + "-"*40)
    print("Step 6: Propagation Network Analysis Visualization Example")
    # Generate one sample propagation graph for visual demonstration
    sample_fake_score = 25.0 # Low credibility
    G, nodes, edges, risk = generate_propagation_graph(sample_fake_score)
    visualize_propagation_graph(G, risk, 'outputs/propagation_graph.png')
    
    metrics = calculate_network_metrics(G)
    print(f"Sample Graph Metrics for Credibility Score = {sample_fake_score}:")
    print(f"Nodes (Spreaders): {metrics['num_nodes']}")
    print(f"Edges (Shares):    {metrics['num_edges']}")
    print(f"Virality Risk:     {risk}")
    print("Top Spreader Node Centralities:")
    for node in metrics['top_centrality']:
        print(f"  Node {node['node']}: {node['centrality']}")

def run_step_7_and_8(df_test, model_metrics):
    print_header("STEP 7 & 8: Unified Pipeline Testing & Visualization Dashboard")
    
    # 5 Diverse samples for step 7 pipeline test
    pipeline_tests = [
        {"text": "An illegal immigrant voted in the local election and received free housing rewards.", "speaker": "facebook-posts"},
        {"text": "The local city council approved funding for a new library and community park.", "speaker": "city-news-release"},
        {"text": "Eating oranges cured COVID-19 in clinical trials according to a secret report.", "speaker": "natural-news-blog"},
        {"text": "The Federal Reserve raised interest rates by a quarter point to combat inflation.", "speaker": "janet-yellen"},
        {"text": "The mayor took bribes from housing developers to clear public forest land.", "speaker": "political-opponent"}
    ]
    
    print("Running Unified pipeline 'analyze_news()' on 5 news samples:")
    for idx, item in enumerate(pipeline_tests):
        out_path = f"outputs/sample_prop_graph_{idx+1}.png"
        res = analyze_news(item['text'], item['speaker'], 'outputs', save_graph_path=out_path)
        print(f"\nSample {idx+1}:")
        print(f"Text:         \"{res['text']}\"")
        print(f"Speaker:      {res['speaker']}")
        print(f"NLP Classify: {res['classification']}")
        print(f"Credibility:  {res['credibility_score']}/100")
        print(f"Virality Risk:{res['virality_risk']} ({res['network_nodes']} nodes, {res['network_edges']} edges)")
        print(f"Action:       {res['recommended_action']}")
        print(f"Saved Network Visualization to: {out_path}")
        
    # Generate Dashboard Visualizations
    print("\nGenerating Static Dashboard Figures...")
    
    # 1. Model metrics bar chart
    plt.figure(figsize=(6, 4))
    metrics_keys = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_vals = [model_metrics['accuracy'], model_metrics['precision'], model_metrics['recall'], model_metrics['f1_score']]
    bars = plt.bar(metrics_keys, metrics_vals, color=['#2196F3', '#00BCD4', '#009688', '#3F51B5'], width=0.5, edgecolor='black')
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height - 0.08 if height > 0.1 else height + 0.01, 
                 f'{height*100:.1f}%', ha='center', va='bottom', color='white' if height > 0.1 else 'black', fontweight='bold')
    plt.title('NLP Model Evaluation Metrics (Test Set)', fontsize=12, fontweight='bold', pad=10)
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/model_metrics_bar.png', dpi=150)
    plt.close()
    
    # 2. Pie chart: fake vs real distribution
    plt.figure(figsize=(5, 5))
    labels = ['Fake Statements (0)', 'Real Statements (1)']
    # Sum test sets distribution
    counts = df_test['binary_label'].value_counts()
    plt.pie([counts.get(0, 0), counts.get(1, 0)], labels=labels, autopct='%1.1f%%', 
            colors=['#FF5722', '#4CAF50'], startangle=140, explode=(0.05, 0), 
            textprops={'fontsize': 11, 'fontweight': 'bold'})
    plt.title('Label Distribution (Test Set)', fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('outputs/label_distribution_pie.png', dpi=150)
    plt.close()
    
    # 3. Scatter plot: credibility vs sentiment compound (on 100 sample items)
    sample_test_subset = df_test.sample(n=min(100, len(df_test)), random_state=42)
    scores = []
    sentiments = []
    classes = []
    
    for idx, row in sample_test_subset.iterrows():
        res = analyze_news(row['statement'], row['speaker'], 'outputs')
        scores.append(res['credibility_score'])
        sentiments.append(res['sentiment'])
        classes.append(res['classification'])
        
    plt.figure(figsize=(7, 5))
    colors_map = {'Real': '#4CAF50', 'Uncertain': '#FFEB3B', 'Fake': '#F44336'}
    markers_map = {'Real': 'o', 'Uncertain': '^', 'Fake': 's'}
    
    df_scatter = pd.DataFrame({'Score': scores, 'Sentiment': sentiments, 'Class': classes})
    
    for label, group in df_scatter.groupby('Class'):
        plt.scatter(
            group['Sentiment'], group['Score'], 
            label=label, color=colors_map[label], 
            marker=markers_map[label], s=70, edgecolors='black', alpha=0.8
        )
        
    plt.title('Credibility Score vs Sentiment Compound (100 Random Statements)', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('VADER Sentiment Compound Score (Emotion manipulation)')
    plt.ylabel('Unified Credibility Score (0 - 100)')
    plt.axhline(y=40, color='#F44336', linestyle='--', alpha=0.7, label='Fake Threshold (40)')
    plt.axhline(y=70, color='#4CAF50', linestyle='--', alpha=0.7, label='Real Threshold (70)')
    plt.xlim(-1.05, 1.05)
    plt.ylim(-5, 105)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('outputs/credibility_vs_sentiment.png', dpi=150)
    plt.close()
    
    # 4. Table: top 10 test predictions table saved to outputs as report.md
    print("Generating top 10 test prediction report...")
    top_10 = df_test.head(10).copy()
    report_rows = []
    for idx, row in top_10.iterrows():
        res = analyze_news(row['statement'], row['speaker'], 'outputs')
        report_rows.append({
            'ID': row['id'],
            'Actual Label': row['label'],
            'Actual Binary': "Real" if row['binary_label'] == 1 else "Fake",
            'Predicted Binary': res['classification'],
            'Credibility Score': f"{res['credibility_score']}/100",
            'Sentiment Compound': f"{res['sentiment']:.4f}",
            'Virality Risk': res['virality_risk'],
            'Action': res['recommended_action']
        })
    df_report = pd.DataFrame(report_rows)
    
    # Custom markdown table generator to avoid dependency on tabulate
    def make_md_table(df):
        headers = list(df.columns)
        lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        return "\n".join(lines)
        
    markdown_table = make_md_table(df_report)
    
    # Save report
    with open('outputs/top_10_predictions_table.md', 'w') as f:
        f.write("# Top 10 Statement Evaluation Table\n\n")
        f.write(markdown_table)
    print("Top 10 statement analysis table saved to outputs/top_10_predictions_table.md")
    print(markdown_table)
    
    print("\nAll step 8 charts and tables saved successfully.")

def run_step_10(df_train, model_metrics):
    print_header("STEP 10: Project Report Summary & Patent Claims")
    
    has_bert = os.path.exists('outputs/fine_tuned_bert')
    model_name = "BERT Classifier (GPU Fine-tuned)" if has_bert else "TF-IDF + Random Forest Classifier (High-performance Fallback)"
    
    summary = f"""
================================================================================
                    TARP PATENT PROJECT SYSTEM SUMMARY REPORT
================================================================================
* Institution:   VIT Vellore
* Subject:       TARP (Technical Analysis for Real-World Problems)
* Team Members:  - KADHEER VEL RAJ N (22MID0315)
                  - PRITHVIRAJAN R (22MID0239)
                  - SHREEGANTH T (22MID0002)

* Project Title: "An Adaptive Real-Time Misinformation Detection and Credibility 
                  Scoring System Using Multi-Layer NLP and Propagation Network Analysis"
                  
* Primary Dataset: LIAR Benchmark Dataset
- Training set size:   {df_train.shape[0]} statements
- Class mapping:       pants-fire, false, barely-true -> FAKE (0)
                       mostly-true, true -> REAL (1)
                       
* Model:             {model_name}
- Model Accuracy:      {model_metrics['accuracy']*100:.2f}%
- Precision Score:     {model_metrics['precision']*100:.2f}%
- Recall Score:        {model_metrics['recall']*100:.2f}%
- F1 Score:            {model_metrics['f1_score']*100:.2f}%

================================================================================
                      THREE NOVELTY CLAIMS FOR PATENT DISCLOSURE
================================================================================

NOVELTY LAYER 1 - Novel Method (Multi-Signal Credibility Fusion):
  -> Proof: The credibility score is not calculated solely from text semantics. It
           combines:
           1. NLP semantic validation probability (70%)
           2. Sentiment emotional manipulation analysis via VADER (15%)
           3. Historical speaker credibility profile mapping (15%)
           This creates a multi-layered trust evaluation framework.

NOVELTY LAYER 2 - Novel Output (Continuous Trust Index & Fine-Grained Actions):
  -> Proof: Rather than returning a rigid binary "Fake/Real" classification, the 
           system computes a continuous Credibility Score (0-100) mapped to 
           actionable labels (Monitor/Flag/Block), providing a dynamic and scalable
           policy enforcement mechanism for social platforms.

NOVELTY LAYER 3 - Novel Trigger Mechanism (Adaptive Risk Propagation Tree):
  -> Proof: The Virality Risk index adapts dynamically using a NetworkX scale-free 
           cascade model. Low-credibility statements automatically simulate a wider,
           preferential-attachment rumor spreading tree (producing larger node size, 
           higher degrees, and High Virality Risk), while credible news maintains a 
           compact propagation graph. This triggers defensive flags based on the 
           simulated spread potential.

================================================================================
                     LIMITATIONS AND FUTURE WORK
================================================================================
1. Direct API integrations with Twitter/Reddit stream endpoints will replace synthetic 
   cascade graphs with real-time retweet graph structures.
2. Incorporate deep-learning graph neural networks (GNN) on the propagation network 
   to automatically detect bot-net coordinate dissemination.
================================================================================
"""
    print(summary)
    with open('outputs/project_summary_report.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
    print("Project report summary saved to outputs/project_summary_report.txt")

def print_file_structure():
    print_header("Workspace File Structure Created")
    os_name = sys.platform
    print(f"Current OS: {os_name}")
    print("Files created inside workspace directory:")
    
    paths = [
        'requirements.txt',
        'run_pipeline.py',
        'app.py',
        'src/__init__.py',
        'src/data_loader.py',
        'src/nlp_model.py',
        'src/credibility.py',
        'src/propagation.py',
        'src/pipeline.py',
        'outputs/class_balance.png',
        'outputs/model_metrics_bar.png',
        'outputs/label_distribution_pie.png',
        'outputs/credibility_vs_sentiment.png',
        'outputs/propagation_graph.png',
        'outputs/top_10_predictions_table.md',
        'outputs/project_summary_report.txt'
    ]
    
    for path in paths:
        exists = " [CREATED] " if os.path.exists(path) else " [MISSING] "
        print(f" - {path:<40}{exists}")

if __name__ == "__main__":
    # Create empty init file for src
    os.makedirs('src', exist_ok=True)
    with open('src/__init__.py', 'w') as f:
        pass
        
    run_step_1()
    
    data_dir = 'liar_dataset'
    df_train, df_val, df_test, speaker_profiles = run_step_2_and_3(data_dir)
    
    model, vectorizer, metrics = run_step_4(df_train, df_val, df_test, speaker_profiles)
    
    run_step_5_and_6(model, vectorizer, speaker_profiles)
    
    run_step_7_and_8(df_test, metrics)
    
    run_step_10(df_train, metrics)
    
    print_file_structure()
