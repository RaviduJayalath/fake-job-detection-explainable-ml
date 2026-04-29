# fake_jobs_pipeline.py
# ===============================================================
# Fake Job Postings — End-to-End Detection Pipeline
# ===============================================================
# - Classic ML using TF-IDF with validation-tuned thresholds
# - Optional class rebalancing (undersampling or SMOTE)
# - Optional Deep Learning (BiLSTM+Attention, TextCNN)
# - SHAP explainability for classic ML; attention-token view for BiLSTM
# - Saves artifacts (vectorizer, models, metrics, thresholds, plots) to ./artifacts
#
# Example:
#   python fake_jobs_pipeline.py --data "E:\Fake job\fake_job_postings.csv" --rebalance smote --save-figs 1
# ---------------------------------------------------------------

import os, sys, time, json, warnings, argparse, math, re, string, random
from pathlib import Path
warnings.filterwarnings("ignore")

# -------------------- CLI --------------------
def parse_args():
    p = argparse.ArgumentParser(description="Fake Job Postings Detection Pipeline")
    p.add_argument("--data", type=str, required=True, help="Path to fake_job_postings.csv")
    p.add_argument("--artifacts", type=str, default="./artifacts", help="Artifacts directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.2)
    p.add_argument("--tfidf-max-features", type=int, default=5000)
    p.add_argument("--ngram-min", type=int, default=1)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--rebalance", type=str, default="none",
                   choices=["none","undersample","smote"],
                   help="Training rebalancing for TF-IDF branch")
    p.add_argument("--run-deep", type=int, default=0, help="Run deep models (1/0)")
    p.add_argument("--save-figs", type=int, default=1, help="Save plots to artifacts (1/0)")
    p.add_argument("--max-vocab", type=int, default=20000)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--emb-dim", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    return p.parse_args()

# -------------------- Utilities --------------------
def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def timestamp():
    return time.strftime("%Y%m%d-%H%M%S")

def set_seeds(seed: int):
    import numpy as np
    np.random.seed(seed)
    random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
    except Exception:
        pass

# -------------------- Imports --------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score, average_precision_score, roc_auc_score,
                             confusion_matrix, roc_curve, auc, precision_recall_curve)

import joblib

# optional imports guarded inside functions
def try_import_imblearn():
    try:
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.over_sampling import SMOTE
        return RandomUnderSampler, SMOTE
    except Exception:
        return None, None

def try_import_tf():
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.models import Model, Sequential
        from tensorflow.keras.layers import (Input, Embedding, LSTM, Bidirectional,
                                             Dense, Dropout, Conv1D, GlobalMaxPooling1D)
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping
        return dict(tf=tf, Tokenizer=Tokenizer, pad_sequences=pad_sequences,
                    Model=Model, Sequential=Sequential, Input=Input, Embedding=Embedding,
                    LSTM=LSTM, Bidirectional=Bidirectional, Dense=Dense, Dropout=Dropout,
                    Conv1D=Conv1D, GlobalMaxPooling1D=GlobalMaxPooling1D,
                    Adam=Adam, EarlyStopping=EarlyStopping)
    except Exception:
        return None

def try_import_shap():
    try:
        import shap
        return shap
    except Exception:
        return None

# -------------------- Text Cleaning --------------------
TEXT_COLS = ['title','company_profile','description','requirements','benefits']
CAT_COLS  = ['location','department','employment_type','required_experience',
             'required_education','industry','function']

def simple_clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    for c in TEXT_COLS:
        if c not in df.columns: df[c] = ""
    df[TEXT_COLS] = df[TEXT_COLS].fillna("").apply(lambda s: s.str.lower().str.strip())
    for c in CAT_COLS:
        if c not in df.columns: df[c] = "Unknown"
    df[CAT_COLS] = df[CAT_COLS].fillna("Unknown")
    if "job_id" in df.columns: df = df.drop(columns=["job_id"])
    if "fraudulent" not in df.columns:
        raise ValueError("Dataset must contain 'fraudulent' column (0/1).")
    df["fraudulent"] = df["fraudulent"].astype(int)
    return df

# -------------------- Models & Training --------------------
def get_models(seed=42):
    return {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "NaiveBayes": MultinomialNB(),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
        "GradBoost": GradientBoostingClassifier(n_estimators=300, random_state=seed),
        "SVM": SVC(kernel="linear", probability=True, class_weight="balanced", random_state=seed)
    }

def tune_threshold(y_true, scores, metric=f1_score):
    ts = np.linspace(0, 1, 201)
    best_t, best_m = 0.5, -1
    for t in ts:
        m = metric(y_true, (scores >= t).astype(int))
        if m > best_m:
            best_m, best_t = m, t
    return float(best_t), float(best_m)

# -------------------- Plotting Helpers --------------------
def save_or_show(fig, path, save_figs):
    if save_figs:
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print("[Saved]", path)
        plt.close(fig)
    else:
        plt.show()

def plot_metrics_bar(metrics_df, outdir, save_figs=True):
    cols = ["Accuracy","F1","PR_AUC","ROC_AUC"]
    fig, ax = plt.subplots(figsize=(10,6))
    x = np.arange(len(metrics_df))
    width = 0.2
    for i, c in enumerate(cols):
        ax.bar(x + (i-1.5)*width, metrics_df[c].values, width=width, label=c, alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(metrics_df.index, rotation=45, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Model Performance (Validation-Tuned Thresholds)")
    ax.legend(loc="best"); ax.grid(True, axis="y", alpha=0.3)
    save_or_show(fig, Path(outdir)/f"metrics_bar_{timestamp()}.png", save_figs)

def plot_roc_curves(all_probs, y_true, outdir, title="ROC Curves", save_figs=True):
    if not all_probs: return
    fig, ax = plt.subplots(figsize=(8,6))
    for m, p in all_probs.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, label=f"{m} (AUC={auc(fpr,tpr):.3f})", linewidth=2)
    ax.plot([0,1],[0,1],'k--',alpha=0.4)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(title); ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    save_or_show(fig, Path(outdir)/f"roc_{timestamp()}.png", save_figs)

def plot_pr_curves(all_probs, y_true, outdir, title="Precision-Recall Curves", save_figs=True):
    if not all_probs: return
    fig, ax = plt.subplots(figsize=(8,6))
    for m, p in all_probs.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ap = average_precision_score(y_true, p)
        ax.plot(rec, prec, label=f"{m} (AP={ap:.3f})", linewidth=2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(title); ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)
    save_or_show(fig, Path(outdir)/f"pr_{timestamp()}.png", save_figs)

def plot_confusions(all_preds, y_true, outdir, title="Confusion Matrices", save_figs=True):
    n = len(all_preds)
    if n == 0: return
    cols = 3; rows = int(math.ceil(n/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4*rows))
    axes = np.array(axes).reshape(-1) if n>1 else [axes]
    i = 0
    for name, yp in all_preds.items():
        cm = confusion_matrix(y_true, yp)
        ax = axes[i]; ax.imshow(cm, cmap="Blues")
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (r,c), val in np.ndenumerate(cm):
            ax.text(c, r, str(val), ha="center", va="center")
        i += 1
    for j in range(i, len(axes)): fig.delaxes(axes[j])
    fig.suptitle(title)
    plt.tight_layout()
    save_or_show(fig, Path(outdir)/f"confusions_{timestamp()}.png", save_figs)

# -------------------- SHAP Explainability --------------------
def run_shap_for_models(models, X_train, X_test, vectorizer, outdir, save_figs=True):
    shap = try_import_shap()
    if shap is None:
        print("[Warn] SHAP not available; skipping explainability.")
        return {}

    import scipy.sparse as sp
    feature_names = vectorizer.get_feature_names_out()
    SHAP_N_BG = min(100, X_train.shape[0])
    SHAP_N_TEST = min(200, X_test.shape[0])

    # sample background & test
    def sample_dense(X, n):
        if sp.issparse(X):
            idx = np.random.choice(X.shape[0], n, replace=False)
            return X[idx].toarray()
        else:
            idx = np.random.choice(X.shape[0], n, replace=False)
            return X[idx]

    shap_values_store = {}
    for name in ["LogReg","RandomForest","GradBoost","SVM"]:
        if name not in models: continue
        model = models[name]
        print(f"[SHAP] Explaining {name} ...")
        X_bg = sample_dense(X_train, SHAP_N_BG)
        X_te = sample_dense(X_test, SHAP_N_TEST)
        try:
            if name in ["LogReg","SVM"]:
                expl = shap.LinearExplainer(model, X_bg, feature_perturbation="interventional")
                sv = expl.shap_values(X_te)
            elif name in ["RandomForest","GradBoost"]:
                expl = shap.TreeExplainer(model, feature_perturbation="interventional", check_additivity=False)
                sv_all = expl.shap_values(X_te)
                sv = sv_all[1] if isinstance(sv_all, list) else sv_all
            else:
                continue
        except Exception as e:
            print(f"[Warn] SHAP failed for {name}:", e); continue

        shap_values_store[name] = sv
        try:
            shap.summary_plot(sv, X_te, feature_names=feature_names, show=False)
            plt.title(f"SHAP Summary — {name}")
            save_or_show(plt.gcf(), Path(outdir)/f"shap_summary_{name}_{timestamp()}.png", save_figs)
        except Exception as e:
            print("[Warn] Could not render SHAP summary plot:", e)
    return shap_values_store

# -------------------- Deep Learning (optional) --------------------
def run_deep_models(tfkit, X_train_text, X_val_text, X_test_text, y_train, y_val, y_test,
                    max_vocab, max_len, emb_dim, batch_size, epochs, outdir, save_figs=True):
    tf = tfkit["tf"]; Tokenizer = tfkit["Tokenizer"]; pad_sequences = tfkit["pad_sequences"]
    Model = tfkit["Model"]; Sequential = tfkit["Sequential"]; Input = tfkit["Input"]
    Embedding = tfkit["Embedding"]; LSTM = tfkit["LSTM"]; Bidirectional = tfkit["Bidirectional"]
    Dense = tfkit["Dense"]; Dropout = tfkit["Dropout"]; Conv1D = tfkit["Conv1D"]
    GlobalMaxPooling1D = tfkit["GlobalMaxPooling1D"]; Adam = tfkit["Adam"]; EarlyStopping = tfkit["EarlyStopping"]

    tokenizer = Tokenizer(num_words=max_vocab, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)
    def to_seq(x): return pad_sequences(tokenizer.texts_to_sequences(x), maxlen=max_len, padding="post")
    X_tr, X_va, X_te = to_seq(X_train_text), to_seq(X_val_text), to_seq(X_test_text)

    class AttentionLayer(tf.keras.layers.Layer):
        def build(self, input_shape):
            self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                     initializer="glorot_uniform", trainable=True)
            self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                     initializer="zeros", trainable=True)
            super().build(input_shape)
        def call(self, x):
            e = tf.keras.backend.tanh(tf.keras.backend.dot(x, self.W) + self.b)
            a = tf.keras.backend.softmax(e, axis=1)
            return tf.reduce_sum(x * a, axis=1)

    # BiLSTM+Attention
    inp = Input(shape=(max_len,))
    x = Embedding(max_vocab, emb_dim, input_length=max_len)(inp)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    att = AttentionLayer()(x)
    out = Dense(1, activation="sigmoid")(att)
    bilstm = Model(inp, out)
    bilstm.compile(loss="binary_crossentropy", optimizer=Adam(1e-3), metrics=["accuracy"])
    bilstm.fit(X_tr, y_train, validation_data=(X_va, y_val),
               epochs=epochs, batch_size=batch_size,
               callbacks=[EarlyStopping(patience=2, restore_best_weights=True)], verbose=1)
    bilstm_scores = bilstm.predict(X_te).ravel()

    # TextCNN
    cnn = Sequential([
        Embedding(max_vocab, emb_dim, input_length=max_len),
        Conv1D(128, 5, activation='relu'),
        GlobalMaxPooling1D(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    cnn.compile(loss="binary_crossentropy", optimizer=Adam(1e-3), metrics=["accuracy"])
    cnn.fit(X_tr, y_train, validation_data=(X_va, y_val),
            epochs=epochs, batch_size=batch_size,
            callbacks=[EarlyStopping(patience=2, restore_best_weights=True)], verbose=1)
    cnn_scores = cnn.predict(X_te).ravel()

    deep_results = {
        "BiLSTM_Attn": {
            "Accuracy": accuracy_score(y_test, (bilstm_scores>=0.5).astype(int)),
            "F1":       f1_score(y_test, (bilstm_scores>=0.5).astype(int)),
            "PR_AUC":   average_precision_score(y_test, bilstm_scores),
            "ROC_AUC":  roc_auc_score(y_test, bilstm_scores),
        },
        "TextCNN": {
            "Accuracy": accuracy_score(y_test, (cnn_scores>=0.5).astype(int)),
            "F1":       f1_score(y_test, (cnn_scores>=0.5).astype(int)),
            "PR_AUC":   average_precision_score(y_test, cnn_scores),
            "ROC_AUC":  roc_auc_score(y_test, cnn_scores),
        }
    }
    deep_df = pd.DataFrame(deep_results).T.sort_values(by="F1", ascending=False)
    deep_path = Path(outdir)/f"deep_metrics_{timestamp()}.csv"
    deep_df.to_csv(deep_path, index=True); print("[Saved]", deep_path)

    # PR & ROC for deep
    fig1, ax1 = plt.subplots(figsize=(8,6))
    for name, scores in {"BiLSTM_Attn": bilstm_scores, "TextCNN": cnn_scores}.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.3f})", linewidth=2)
    ax1.plot([0,1],[0,1],'k--',alpha=0.4); ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR")
    ax1.set_title("ROC — Deep Models"); ax1.legend(); ax1.grid(True, alpha=0.3)
    save_or_show(fig1, Path(outdir)/f"roc_deep_{timestamp()}.png", save_figs)

    fig2, ax2 = plt.subplots(figsize=(8,6))
    for name, scores in {"BiLSTM_Attn": bilstm_scores, "TextCNN": cnn_scores}.items():
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax2.plot(rec, prec, label=f"{name} (AP={ap:.3f})", linewidth=2)
        ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("PR — Deep Models"); ax2.legend(loc="lower left"); ax2.grid(True, alpha=0.3)
    save_or_show(fig2, Path(outdir)/f"pr_deep_{timestamp()}.png", save_figs)

    return deep_df, bilstm, tokenizer

# -------------------- MAIN --------------------
def main():
    args = parse_args()
    ensure_dir(args.artifacts)
    set_seeds(args.seed)

    # Load & clean
    print("[Load]", args.data)
    df = pd.read_csv(args.data)
    df = clean_dataframe(df)
    df["text"] = df[TEXT_COLS].agg(" ".join, axis=1).apply(simple_clean_text)
    y = df["fraudulent"].astype(int)
    X_text = df["text"]
    print("[Info] shape:", df.shape, "positives:", int(y.sum()))

    # Split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    X_train_text, X_val_text, y_train, y_val = train_test_split(
        X_train_text, y_train, test_size=args.val_size, random_state=args.seed, stratify=y_train
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=args.tfidf_max_features,
                                 ngram_range=(args.ngram_min, args.ngram_max))
    X_train = vectorizer.fit_transform(X_train_text)
    X_val   = vectorizer.transform(X_val_text)
    X_test  = vectorizer.transform(X_test_text)
    print("[Info] vocab:", len(vectorizer.get_feature_names_out()))
    joblib.dump(vectorizer, Path(args.artifacts)/f"tfidf_{timestamp()}.joblib")

    # Rebalance (optional)
    X_fit, y_fit = X_train, y_train
    if args.rebalance != "none":
        RUS, SMOTE = try_import_imblearn()
        if args.rebalance == "undersample" and RUS is not None:
            rus = RUS(random_state=args.seed)
            X_fit, y_fit = rus.fit_resample(X_train, y_train)
            print("[Rebalance] undersample:", X_train.shape, "->", X_fit.shape)
        elif args.rebalance == "smote" and SMOTE is not None:
            sm = SMOTE(random_state=args.seed)
            X_fit, y_fit = sm.fit_resample(X_train, y_train)
            print("[Rebalance] SMOTE:", X_train.shape, "->", X_fit.shape)
        else:
            print("[Warn] imblearn not available; proceeding without rebalancing.")

    # Train classic models + threshold tuning
    models = get_models(args.seed)
    results, preds, probs, tuned = {}, {}, {}, {}
    for name, model in models.items():
        print("[Train]", name)
        model.fit(X_fit, y_fit)
        if hasattr(model, "predict_proba"):
            val_scores = model.predict_proba(X_val)[:,1]
            test_scores = model.predict_proba(X_test)[:,1]
        else:
            val_scores = model.decision_function(X_val)
            test_scores = model.decision_function(X_test)
            # normalize to [0,1]
            val_scores = (val_scores - val_scores.min()) / (val_scores.max() - val_scores.min() + 1e-12)
            test_scores = (test_scores - test_scores.min()) / (test_scores.max() - test_scores.min() + 1e-12)

        t_star, _ = tune_threshold(y_val.values, val_scores, f1_score)
        tuned[name] = t_star
        y_pred = (test_scores >= t_star).astype(int)

        preds[name] = y_pred
        probs[name] = test_scores
        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1":       f1_score(y_test, y_pred),
            "PR_AUC":   average_precision_score(y_test, test_scores),
            "ROC_AUC":  roc_auc_score(y_test, test_scores),
            "Threshold": t_star,
        }

        joblib.dump(model, Path(args.artifacts)/f"{name}_{timestamp()}.joblib")

    metrics_df = pd.DataFrame(results).T.sort_values(by="F1", ascending=False)
    metrics_path = Path(args.artifacts)/f"metrics_{timestamp()}.csv"
    metrics_df.to_csv(metrics_path, index=True); print("[Saved]", metrics_path)

    with open(Path(args.artifacts)/f"thresholds_{timestamp()}.json","w") as f:
        json.dump({k: float(v) for k,v in tuned.items()}, f, indent=2)

    # Charts — classic models
    plot_metrics_bar(metrics_df, args.artifacts, save_figs=bool(args.save_figs))
    plot_roc_curves(probs, y_test.values, args.artifacts, title="ROC — Classic ML", save_figs=bool(args.save_figs))
    plot_pr_curves(probs, y_test.values, args.artifacts, title="PR — Classic ML", save_figs=bool(args.save_figs))
    plot_confusions(preds, y_test.values, args.artifacts, title="Confusion Matrices — Classic ML", save_figs=bool(args.save_figs))

    # Explainability — classic models
    run_shap_for_models(models, X_train, X_test, vectorizer, args.artifacts, save_figs=bool(args.save_figs))

    # Optional deep
    if args.run_deep:
        tfkit = try_import_tf()
        if tfkit is None:
            print("[Warn] TensorFlow not available; skipping deep models.")
        else:
            run_deep_models(
                tfkit, X_train_text, X_val_text, X_test_text, y_train, y_val, y_test,
                args.max_vocab, args.max_len, args.emb_dim, args.batch_size, args.epochs,
                args.artifacts, save_figs=bool(args.save_figs)
            )

    print("\n[Done] All artifacts and plots saved to:", Path(args.artifacts).resolve())
    print(metrics_df.round(4))

if __name__ == "__main__":
    main()
