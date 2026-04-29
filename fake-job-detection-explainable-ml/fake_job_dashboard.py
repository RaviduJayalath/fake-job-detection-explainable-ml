# ----------------------------
# Interactive Dashboard with SHAP Explainability
# ----------------------------
import pandas as pd
import numpy as np
import shap
import joblib
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objects as go

# ----------------------------
# Load Models & Data
# ----------------------------
# Load saved models
rf_model = joblib.load("rf_model.pkl")
gb_model = joblib.load("gb_model.pkl")
bilstm_model = joblib.load("bilstm_model.pkl")
textcnn_model = joblib.load("textcnn_model.pkl")

# Load test data
X_test = np.load("X_test.npy", allow_pickle=True)
y_test = np.load("y_test.npy", allow_pickle=True)

# For SHAP (tree models need dense matrix)
X_test_dense = np.load("X_test_dense.npy", allow_pickle=True)

# ----------------------------
# Generate Predictions
# ----------------------------
# Tree models
rf_probs = rf_model.predict_proba(X_test)[:, 1]
rf_preds = (rf_probs > 0.5).astype(int)

gb_probs = gb_model.predict_proba(X_test)[:, 1]
gb_preds = (gb_probs > 0.5).astype(int)

# Deep learning models
bilstm_probs = bilstm_model.predict(X_test).ravel()
bilstm_preds = (bilstm_probs > 0.5).astype(int)

textcnn_probs = textcnn_model.predict(X_test).ravel()
textcnn_preds = (textcnn_probs > 0.5).astype(int)

# ----------------------------
# Organize results
# ----------------------------
all_preds = {
    "Random Forest": rf_preds,
    "Gradient Boosting": gb_preds,
    "BiLSTM": bilstm_preds,
    "TextCNN": textcnn_preds
}

all_probs = {
    "Random Forest": rf_probs,
    "Gradient Boosting": gb_probs,
    "BiLSTM": bilstm_probs,
    "TextCNN": textcnn_probs
}

tree_models = {"Random Forest": rf_model, "Gradient Boosting": gb_model}

# ----------------------------
# Compute metrics
# ----------------------------
metrics = {}
for name, preds in all_preds.items():
    probs = all_probs[name]
    fpr, tpr, _ = roc_curve(y_test, probs)
    precision, recall, _ = precision_recall_curve(y_test, probs)

    metrics[name] = {
        "F1": f1_score(y_test, preds),
        "ROC-AUC": roc_auc_score(y_test, probs),
        "AP": average_precision_score(y_test, probs),
        "ConfusionMatrix": confusion_matrix(y_test, preds),
        "FPR": fpr,
        "TPR": tpr,
        "Precision": precision,
        "Recall": recall
    }

best_model = max(metrics.items(), key=lambda x: x[1]["F1"])[0]

# ----------------------------
# Initialize Dash App
# ----------------------------
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Fake Job Detection Model Dashboard with SHAP", style={'textAlign': 'center'}),

    html.Div([
        html.Label("Select Model:"),
        dcc.Dropdown(
            id='model-dropdown',
            options=[{'label': name, 'value': name} for name in metrics.keys()],
            value=best_model
        )
    ], style={'width': '40%', 'margin': 'auto'}),

    html.Hr(),

    html.Div(id='metrics-div', style={'textAlign': 'center', 'fontSize': 18}),

    html.Div([
        dcc.Graph(id='confusion-matrix'),
        dcc.Graph(id='roc-pr-curve'),
        dcc.Graph(id='shap-plot')
    ])
])

# ----------------------------
# Callbacks
# ----------------------------
@app.callback(
    Output('metrics-div', 'children'),
    Output('confusion-matrix', 'figure'),
    Output('roc-pr-curve', 'figure'),
    Output('shap-plot', 'figure'),
    Input('model-dropdown', 'value')
)
def update_dashboard(model_name):
    m = metrics[model_name]

    # Metrics text
    metrics_text = f"🏆 Model: {model_name} | F1-Score: {m['F1']:.3f} | ROC-AUC: {m['ROC-AUC']:.3f} | AP: {m['AP']:.3f}"

    # Confusion Matrix
    cm = m['ConfusionMatrix']
    cm_fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted 0', 'Predicted 1'],
        y=['Actual 0', 'Actual 1'],
        colorscale='Blues',
        showscale=True,
        text=cm,
        texttemplate="%{text}"
    ))
    cm_fig.update_layout(title=f'Confusion Matrix - {model_name}')

    # ROC & PR Curves
    roc_pr_fig = go.Figure()
    roc_pr_fig.add_trace(go.Scatter(x=m['FPR'], y=m['TPR'], mode='lines', name='ROC Curve'))
    roc_pr_fig.add_trace(go.Scatter(x=m['Recall'], y=m['Precision'], mode='lines', name='PR Curve'))
    roc_pr_fig.update_layout(title=f'ROC & Precision-Recall Curves - {model_name}',
                             xaxis_title='False Positive Rate / Recall',
                             yaxis_title='True Positive Rate / Precision')

    # SHAP plot for tree models only
    if model_name in tree_models:
        explainer = shap.TreeExplainer(tree_models[model_name])
        shap_values = explainer(X_test_dense)
        shap.summary_plot(shap_values, X_test_dense, plot_type="bar", show=False)
        shap_fig = go.Figure()
        shap_fig.add_annotation(text="SHAP summary plotted separately (matplotlib backend).",
                                xref="paper", yref="paper",
                                showarrow=False, font=dict(size=18))
    else:
        shap_fig = go.Figure()
        shap_fig.add_annotation(text="SHAP plots available for Tree Models only.",
                                xref="paper", yref="paper",
                                showarrow=False, font=dict(size=18))

    return metrics_text, cm_fig, roc_pr_fig, shap_fig


# ----------------------------
# Run the App
# ----------------------------
if __name__ == '__main__':
    app.run_server(debug=True)
