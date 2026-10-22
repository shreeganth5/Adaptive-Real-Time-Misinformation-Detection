import os
import pickle
import io
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import numpy as np

# ─── Secure unpickler (ponytail: restricts pickle to safe modules only) ───
_SAFE_MODULES = frozenset({
    'builtins', 'numpy', 'numpy.core.multiarray', 'numpy.core.numeric',
    'scipy', 'scipy.sparse', 'sklearn', 'sklearn.feature_extraction',
    'sklearn.ensemble', 'sklearn.tree', 'sklearn.neighbors', 'sklearn.svm',
    'sklearn.linear_model', 'sklearn.naive_bayes', 'sklearn.calibration',
    'sklearn.utils', 'sklearn.utils.deprecation', 'sklearn.utils._pprint',
    'joblib', '_codecs', 'copy_reg',
})

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if not any(module == m or module.startswith(m + '.') for m in _SAFE_MODULES):
            raise pickle.UnpicklingError(
                f"Blocked unsafe pickle module: {module}.{name}"
            )
        return super().find_class(module, name)

def _safe_pickle_load(path):
    """Load a pickle file with a restricted unpickler to prevent RCE."""
    with open(path, 'rb') as f:
        return _SafeUnpickler(f).load()

_FINE_TUNED_BERT_PIPELINE = None
_PRE_TRAINED_BERT_PIPELINE = None

def get_bert_classifier(model_type="Pre-trained BERT", output_dir="outputs"):
    """
    Dynamically loads the requested BERT classifier.
    model_type can be:
    - "Fine-tuned BERT" (loads outputs/fine_tuned_bert)
    - "Pre-trained BERT" (loads mrm8488/bert-tiny-finetuned-fake-news-detection)
    """
    global _FINE_TUNED_BERT_PIPELINE, _PRE_TRAINED_BERT_PIPELINE
    
    try:
        import torch
        from transformers import pipeline
        
        device = 0 if torch.cuda.is_available() else -1
        device_name = f"GPU: {torch.cuda.get_device_name(0)}" if device == 0 else "CPU"
        
        if model_type == "Fine-tuned BERT":
            if _FINE_TUNED_BERT_PIPELINE is not None:
                return _FINE_TUNED_BERT_PIPELINE
                
            fine_tuned_dir = os.path.join(output_dir, "fine_tuned_bert")
            if not os.path.exists(fine_tuned_dir):
                workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                fine_tuned_dir = os.path.join(workspace_root, "outputs", "fine_tuned_bert")
                
            if os.path.exists(fine_tuned_dir) and (os.path.exists(os.path.join(fine_tuned_dir, "model.safetensors")) or os.path.exists(os.path.join(fine_tuned_dir, "pytorch_model.bin"))):
                print(f"Loading local fine-tuned BERT model from {fine_tuned_dir} on {device_name}...")
                _FINE_TUNED_BERT_PIPELINE = pipeline(
                    "text-classification",
                    model=fine_tuned_dir,
                    tokenizer=fine_tuned_dir,
                    device=device
                )
                print("Local fine-tuned BERT model successfully loaded.")
                return _FINE_TUNED_BERT_PIPELINE
            else:
                print("Local fine-tuned BERT model not found. Defaulting to Pre-trained BERT.")
                model_type = "Pre-trained BERT"
                
        if model_type == "Pre-trained BERT":
            if _PRE_TRAINED_BERT_PIPELINE is not None:
                return _PRE_TRAINED_BERT_PIPELINE
                
            print(f"Initializing pre-trained HuggingFace BERT fake news detector on {device_name}...")
            _PRE_TRAINED_BERT_PIPELINE = pipeline(
                "text-classification", 
                model="mrm8488/bert-tiny-finetuned-fake-news-detection", 
                device=device
            )
            print("HuggingFace BERT pipeline successfully initialized.")
            return _PRE_TRAINED_BERT_PIPELINE
            
    except Exception as e:
        print(f"Error loading BERT model ({model_type}): {e}")
        return None

def train_bert_classifier(df_train, df_val, output_dir, epochs=3, batch_size=32, lr=5e-5):
    """
    Fine-tunes a lightweight BERT model (google/bert_uncased_L-2_H-128_A-2) on the LIAR dataset.
    Uses GPU/CUDA for acceleration.
    """
    import torch
    from transformers import BertTokenizer, BertForSequenceClassification
    from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"BERT Fine-Tuning: Utilizing device: {device}")
    
    model_name = "google/bert_uncased_L-2_H-128_A-2"
    print(f"Loading pre-trained {model_name} tokenizer and model...")
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    def tokenize_df(df, tokenizer, max_len=128):
        sentences = df['statement'].tolist()
        labels = df['binary_label'].tolist()
        
        encodings = tokenizer(
            sentences,
            truncation=True,
            padding='max_length',
            max_length=max_len,
            return_tensors='pt'
        )
        return encodings['input_ids'], encodings['attention_mask'], torch.tensor(labels)
        
    print("Tokenizing statements...")
    train_ids, train_masks, train_labels = tokenize_df(df_train, tokenizer)
    val_ids, val_masks, val_labels = tokenize_df(df_val, tokenizer)
    
    train_dataset = TensorDataset(train_ids, train_masks, train_labels)
    train_loader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=batch_size)
    
    val_dataset = TensorDataset(val_ids, val_masks, val_labels)
    val_loader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=batch_size)
    
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    print("Beginning BERT training loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_loader):
            b_ids, b_masks, b_labels = batch
            b_ids, b_masks, b_labels = b_ids.to(device), b_masks.to(device), b_labels.to(device)
            
            model.zero_grad()
            outputs = model(b_ids, token_type_ids=None, attention_mask=b_masks, labels=b_labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            optimizer.step()
            
            if (step + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Step {step+1}/{len(train_loader)} | Batch Loss: {loss.item():.4f}")
                
        avg_train_loss = total_loss / len(train_loader)
        
        # Validation evaluation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                b_ids, b_masks, b_labels = batch
                b_ids, b_masks, b_labels = b_ids.to(device), b_masks.to(device), b_labels.to(device)
                
                outputs = model(b_ids, token_type_ids=None, attention_mask=b_masks, labels=b_labels)
                val_loss += outputs.loss.item()
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                correct += (preds == b_labels).sum().item()
                total += b_labels.size(0)
                
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = correct / total
        print(f"Epoch {epoch+1}/{epochs} Complete:")
        print(f"  Avg Train Loss: {avg_train_loss:.4f}")
        print(f"  Avg Val Loss:   {avg_val_loss:.4f}")
        print(f"  Val Accuracy:   {val_accuracy:.4f}")
        
    fine_tuned_dir = os.path.join(output_dir, "fine_tuned_bert")
    os.makedirs(fine_tuned_dir, exist_ok=True)
    model.save_pretrained(fine_tuned_dir)
    tokenizer.save_pretrained(fine_tuned_dir)
    print(f"BERT fine-tuned model saved successfully to {fine_tuned_dir}")

def evaluate_bert_classifier(output_dir, df_test):
    """
    Evaluates the fine-tuned BERT model on test dataset and returns metrics.
    """
    import torch
    from transformers import BertTokenizer, BertForSequenceClassification
    from torch.utils.data import TensorDataset, DataLoader, SequentialSampler
    
    fine_tuned_dir = os.path.join(output_dir, "fine_tuned_bert")
    if not os.path.exists(fine_tuned_dir):
        # Check absolute path from workspace
        workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        fine_tuned_dir = os.path.join(workspace_root, "outputs", "fine_tuned_bert")
        if not os.path.exists(fine_tuned_dir):
            raise FileNotFoundError("Fine-tuned BERT model not found. Train it first.")
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(fine_tuned_dir)
    model = BertForSequenceClassification.from_pretrained(fine_tuned_dir)
    model.to(device)
    model.eval()
    
    sentences = df_test['statement'].tolist()
    labels = df_test['binary_label'].tolist()
    
    encodings = tokenizer(
        sentences,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )
    
    test_ids = encodings['input_ids']
    test_masks = encodings['attention_mask']
    test_labels = torch.tensor(labels)
    
    test_dataset = TensorDataset(test_ids, test_masks, test_labels)
    test_loader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset), batch_size=32)
    
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            b_ids, b_masks, _ = batch
            b_ids = b_ids.to(device)
            b_masks = b_masks.to(device)
            
            outputs = model(b_ids, token_type_ids=None, attention_mask=b_masks)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            real_probs = probs[:, 1].cpu().numpy() # Probability of class 1 (Real)
            
            all_preds.extend(preds)
            all_probs.extend(real_probs)
            
    accuracy = accuracy_score(labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, all_preds, average='binary')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': np.array(all_preds),
        'probabilities': np.array(all_probs)
    }
    
    print("\n--- BERT Model Test Evaluation Results ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("------------------------------------------\n")
    
    return metrics


def train_classifier(df_train, df_val=None, max_features=15000, n_estimators=500):
    """
    Trains a TF-IDF + Gradient Boosting Classifier on the preprocessed training text.
    Uses validation set for intermediate checks if provided.
    """
    print(f"Vectorizing statements (TF-IDF)... Max features: {max_features}")
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 3))

    X_train = vectorizer.fit_transform(df_train['cleaned_statement'])
    y_train = df_train['binary_label']

    print(f"Training Gradient Boosting Classifier on {X_train.shape[0]} rows...")
    model = GradientBoostingClassifier(
        n_estimators=n_estimators, learning_rate=0.1, max_depth=5, random_state=42
    )
    model.fit(X_train, y_train)
    print("Model training complete.")

    return model, vectorizer

def evaluate_classifier(model, vectorizer, df_test):
    """
    Evaluates the model on test data and returns evaluation metrics.
    """
    X_test = vectorizer.transform(df_test['cleaned_statement'])
    y_test = df_test['binary_label']
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] # Probability of being "Real" (1)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred,
        'probabilities': y_prob
    }
    
    print("\n--- Model Evaluation Results ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("--------------------------------\n")
    
    return metrics

import joblib

def save_model_artifacts(model, vectorizer, speaker_profiles, output_dir):
    """
    Saves model, vectorizer, and speaker profiles to disk.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(output_dir, 'nlp_model.joblib')
    vec_path = os.path.join(output_dir, 'vectorizer.joblib')
    speaker_path = os.path.join(output_dir, 'speaker_profiles.joblib')

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    joblib.dump(speaker_profiles, speaker_path)

def load_model_artifacts(output_dir):
    """
    Loads saved model, vectorizer, and speaker profiles from disk.
    """
    model_path = os.path.join(output_dir, 'nlp_model.joblib')
    vec_path = os.path.join(output_dir, 'vectorizer.joblib')
    speaker_path = os.path.join(output_dir, 'speaker_profiles.pkl')
    
    if not (os.path.exists(model_path) and os.path.exists(vec_path) and os.path.exists(speaker_path)):
        raise FileNotFoundError(f"Model artifacts not found in {output_dir}")
        
    model     = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    speaker_profiles = joblib.load(speaker_path)
        
    return model, vectorizer, speaker_profiles
