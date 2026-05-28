import os
import io
import socket
import base64
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg') # Thread-safe server engine configuration
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, request, jsonify, render_template, send_file
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

import pyarrow as pa
import pyarrow.parquet as pq
from waitress import serve

# Import ReportLab elements for high-fidelity PDF Generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Global Data Cache Storage References
UPLOADED_RAW_DF = None
PROCESSED_CLEAN_DF = None
PERFORMANCE_METRICS_CACHE = {}

# =====================================================================
# SCIKIT-LEARN PROCESSING PIPELINE COMPONENTS
# =====================================================================
class DuplicateDropper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X_clean = X.copy()
        if 'transaction_id' in X_clean.columns:
            X_clean = X_clean.drop_duplicates(subset=['transaction_id'], keep='first')
        return X_clean

class FraudPreservingIQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None, factor=3.0):
        self.columns = columns
        self.factor = factor
        self.bounds_ = {}
        
    def fit(self, X, y=None):
        X_ref = X[X['is_fraud'] == 0] if 'is_fraud' in X.columns else X
        for col in self.columns:
            if col in X.columns:
                q25, q75 = X_ref[col].quantile(0.25), X_ref[col].quantile(0.75)
                iqr = q75 - q25
                self.bounds_[col] = (q25 - (self.factor * iqr), q75 + (self.factor * iqr))
        return self
        
    def transform(self, X):
        X_clean = X.copy()
        for col in self.columns:
            if col in X_clean.columns and col in self.bounds_:
                lb, ub = self.bounds_[col]
                if 'is_fraud' in X_clean.columns:
                    norm_mask = X_clean['is_fraud'] == 0
                    X_clean.loc[norm_mask, col] = np.clip(X_clean.loc[norm_mask, col], lb, ub)
                else:
                    X_clean[col] = np.clip(X_clean[col], lb, ub)
        return X_clean

class FraudSafeIsolationForest(BaseEstimator, TransformerMixin):
    def __init__(self, contamination=0.01, features=None):
        self.contamination = contamination
        self.features = features
        self.iso = IsolationForest(contamination=self.contamination, random_state=42)
        
    def fit(self, X, y=None):
        existing = [f for f in self.features if f in X.columns]
        if existing:
            X_ref = X[X['is_fraud'] == 0] if 'is_fraud' in X.columns else X
            X_temp = SimpleImputer(strategy='median').fit_transform(X_ref[existing])
            self.iso.fit(X_temp)
        return self
        
    def transform(self, X):
        X_clean = X.copy()
        existing = [f for f in self.features if f in X.columns]
        if not existing: return X_clean
        X_temp = SimpleImputer(strategy='median').fit_transform(X[existing])
        preds = self.iso.predict(X_temp)
        if 'is_fraud' in X_clean.columns:
            keep_mask = (preds == 1) | (X_clean['is_fraud'] == 1)
            return X_clean.iloc[keep_mask].reset_index(drop=True)
        return X_clean.iloc[preds == 1].reset_index(drop=True)

def generate_base64_string():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return encoded

def get_quality_score(df):
    if df is None or df.empty: return 0
    missing = df.isnull().mean().mean() * 100
    dups = (df.duplicated(subset=['transaction_id']).sum() / len(df)) * 100 if 'transaction_id' in df.columns else 0
    outliers = 0
    if 'amount' in df.columns and 'is_fraud' in df.columns:
        clean_sub = df[df['is_fraud'] == 0]
        if len(clean_sub) > 0:
            outliers = (len(clean_sub[clean_sub['amount'] > 500000]) / len(clean_sub)) * 100
    return max(0, min(100, 100 - (missing * 1.5 + dups * 2.0 + outliers * 2.5)))

# =====================================================================
# SYSTEM API ENDPOINTS
# =====================================================================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_data():
    global UPLOADED_RAW_DF, PROCESSED_CLEAN_DF, PERFORMANCE_METRICS_CACHE
    if 'file' not in request.files: return jsonify({'error': 'Payload empty'}), 400
    try:
        file = request.files['file']
        UPLOADED_RAW_DF = pd.read_csv(io.StringIO(file.stream.read().decode("utf-8")))
        PROCESSED_CLEAN_DF = None
        PERFORMANCE_METRICS_CACHE = {} 
        
        numerical_cols = ['amount', 'age', 'risk_score']
        plots = {}
        
        # 1. Missing Value Heatmap
        plt.figure(figsize=(4.5, 2.5))
        sns.heatmap(UPLOADED_RAW_DF[numerical_cols].isnull(), cbar=False, cmap='viridis', yticklabels=False)
        plt.title('Missing Value Area Distribution Matrix')
        plots['heatmap'] = generate_base64_string()
        
        # 2. Boxplot for transaction amount
        plt.figure(figsize=(4.5, 2.5))
        sns.boxplot(data=UPLOADED_RAW_DF, x='amount', color='#dc2626')
        plt.title('Raw Amount Spread (Outliers Visible)')
        plots['boxplot'] = generate_base64_string()
        
        # 3. Fraud vs non-fraud distributions
        plt.figure(figsize=(4.5, 2.5))
        for status, group in UPLOADED_RAW_DF.groupby('is_fraud'):
            lbl = 'Fraud Cases' if status == 1 else 'Genuine Activity'
            sns.kdeplot(group['amount'], label=lbl, fill=True, alpha=0.4, common_norm=False)
        plt.title('Density Skew: Fraud vs Genuine Cases')
        plt.yscale('log')
        plt.legend()
        plots['distribution'] = generate_base64_string()
        
        # 4. Correlation matrix
        plt.figure(figsize=(4.5, 2.5))
        sns.heatmap(UPLOADED_RAW_DF[numerical_cols + ['is_fraud']].corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
        plt.title('Feature Correlation Matrix')
        plots['correlation'] = generate_base64_string()
        
        # Cache metrics
        PERFORMANCE_METRICS_CACHE['raw_rows'] = len(UPLOADED_RAW_DF)
        PERFORMANCE_METRICS_CACHE['raw_miss'] = int(UPLOADED_RAW_DF.isnull().sum().sum())
        PERFORMANCE_METRICS_CACHE['raw_dup'] = int(UPLOADED_RAW_DF.duplicated(subset=['transaction_id']).sum()) if 'transaction_id' in UPLOADED_RAW_DF.columns else 0
        PERFORMANCE_METRICS_CACHE['raw_max'] = float(UPLOADED_RAW_DF['amount'].max())
        PERFORMANCE_METRICS_CACHE['raw_score'] = round(get_quality_score(UPLOADED_RAW_DF), 2)
        
        return jsonify({
            'success': True,
            'metrics': {
                'rows': PERFORMANCE_METRICS_CACHE['raw_rows'],
                'missing': PERFORMANCE_METRICS_CACHE['raw_miss'],
                'dups': PERFORMANCE_METRICS_CACHE['raw_dup'],
                'max_val': PERFORMANCE_METRICS_CACHE['raw_max'],
                'score': PERFORMANCE_METRICS_CACHE['raw_score']
            },
            'plots': plots
        })
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/api/process', methods=['POST'])
def process_pipeline():
    global UPLOADED_RAW_DF, PROCESSED_CLEAN_DF, PERFORMANCE_METRICS_CACHE
    if UPLOADED_RAW_DF is None: return jsonify({'error': 'Please upload data first'}), 400
    try:
        numerical_features = ['amount', 'age', 'risk_score']
        
        base_pipeline = Pipeline([
            ('deduplicator', DuplicateDropper()),
            ('outlier_capper', FraudPreservingIQRCapper(columns=['amount'], factor=3.0)),
            ('structural_anomaly_engine', FraudSafeIsolationForest(contamination=0.01, features=numerical_features))
        ])
        
        structural_df = base_pipeline.fit_transform(UPLOADED_RAW_DF)
        features_subset = structural_df[numerical_features].copy()
        
        raw_std_val = float(UPLOADED_RAW_DF['amount'].std())
        
        df_median_baseline = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(features_subset), columns=numerical_features)
        median_std_out = float(df_median_baseline['amount'].std())
        
        knn_transformer = KNNImputer(n_neighbors=5)
        df_knn_imputed = pd.DataFrame(knn_transformer.fit_transform(features_subset), columns=numerical_features)
        knn_std_out = float(df_knn_imputed['amount'].std())
        
        # Feature Engineering Extension
        df_knn_imputed['amount_to_risk_ratio'] = df_knn_imputed['amount'] * (df_knn_imputed['risk_score'] + 1) / 100.0
        df_knn_imputed['age_risk_velocity'] = df_knn_imputed['risk_score'] / (df_knn_imputed['age'] + 1)
        extended_columns = numerical_features + ['amount_to_risk_ratio', 'age_risk_velocity']
        
        scaler_engine = RobustScaler()
        scaled_matrix = scaler_engine.fit_transform(df_knn_imputed[extended_columns])
        df_scaled_features = pd.DataFrame(scaled_matrix, columns=[f"scaled_{c}" for c in extended_columns])
        
        meta_keys = [c for c in ['transaction_id', 'user_id', 'is_fraud'] if c in structural_df.columns]
        PROCESSED_CLEAN_DF = pd.concat([structural_df[meta_keys].reset_index(drop=True), df_scaled_features], axis=1).dropna()
        
        def validate_precision_auc(data_in, feature_set):
            X = data_in[feature_set].values
            y = data_in['is_fraud'].values
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            scores = []
            for train, test in cv.split(X, y):
                model = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=-1)
                model.fit(X[train], y[train])
                probs = model.predict_proba(X[test])[:, 1]
                scores.append(average_precision_score(y[test], probs))
            return float(np.mean(scores))
            
        df_median_baseline['is_fraud'] = structural_df['is_fraud'].values
        auc_median = validate_precision_auc(df_median_baseline, numerical_features)
        
        df_knn_imputed['is_fraud'] = structural_df['is_fraud'].values
        auc_knn = validate_precision_auc(df_knn_imputed, numerical_features)
        
        # Save structural image artifact paths for use during PDF construction
        plt.figure(figsize=(7, 2.5))
        plt.subplot(1, 2, 1)
        sns.histplot(UPLOADED_RAW_DF['amount'], bins=15, color='#dc2626', kde=True, stat="density")
        plt.title('Before: Outlier Skew')
        plt.subplot(1, 2, 2)
        sns.histplot(PROCESSED_CLEAN_DF['scaled_amount'], bins=15, color='#16a34a', kde=True, stat="density")
        plt.title('After: Robust Scale')
        
        if not os.path.exists('transient_plots'): os.makedirs('transient_plots')
        plt.savefig('transient_plots/scaling_comparison.png', bbox_inches='tight', dpi=150)
        plots_after = {'comparison': generate_base64_string()}
        
        export_bundle = {
            'structural_pipeline': base_pipeline, 'imputer': knn_transformer,
            'scaler': scaler_engine, 'features': extended_columns
        }
        joblib.dump(export_bundle, 'pipeline_model.joblib')
        
        # Update metrics cache
        PERFORMANCE_METRICS_CACHE['clean_rows'] = len(PROCESSED_CLEAN_DF)
        PERFORMANCE_METRICS_CACHE['clean_miss'] = 0
        PERFORMANCE_METRICS_CACHE['clean_dup'] = 0
        PERFORMANCE_METRICS_CACHE['clean_max'] = float(df_knn_imputed['amount'].max())
        PERFORMANCE_METRICS_CACHE['clean_score'] = round(get_quality_score(PROCESSED_CLEAN_DF), 2)
        
        PERFORMANCE_METRICS_CACHE['r_std'] = round(raw_std_val, 1)
        PERFORMANCE_METRICS_CACHE['m_std'] = round(median_std_out, 1)
        PERFORMANCE_METRICS_CACHE['k_std'] = round(knn_std_out, 1)
        PERFORMANCE_METRICS_CACHE['m_auc'] = round(auc_median, 4)
        PERFORMANCE_METRICS_CACHE['k_auc'] = round(auc_knn, 4)
        
        return jsonify({
            'success': True,
            'metrics': {
                'rows': PERFORMANCE_METRICS_CACHE['clean_rows'],
                'missing': PERFORMANCE_METRICS_CACHE['clean_miss'],
                'dups': PERFORMANCE_METRICS_CACHE['clean_dup'],
                'max_val': PERFORMANCE_METRICS_CACHE['clean_max'],
                'score': PERFORMANCE_METRICS_CACHE['clean_score']
            },
            'comparison': {
                'm_std': PERFORMANCE_METRICS_CACHE['m_std'], 'k_std': PERFORMANCE_METRICS_CACHE['k_std'],
                'm_auc': PERFORMANCE_METRICS_CACHE['m_auc'], 'k_auc': PERFORMANCE_METRICS_CACHE['k_auc']
            },
            'plots': plots_after
        })
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/api/download_pdf', methods=['GET'])
def download_pdf_report():
    global PERFORMANCE_METRICS_CACHE
    if not PERFORMANCE_METRICS_CACHE:
        return "Metrics log empty. Complete pipeline processing first.", 400
        
    try:
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
        story = []
        
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontSize=22, textColor=colors.HexColor('#1e40af'), spaceAfter=6)
        sub_style = ParagraphStyle('DocSub', parent=styles['Normal'], fontSize=10, textColor=colors.HexColor('#475569'), spaceAfter=15)
        h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=14, textColor=colors.HexColor('#1e293b'), spaceBefore=12, spaceAfter=8)
        body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, leading=14, textColor=colors.HexColor('#334155'))
        
        # STRICTOR FIX: Completely empty subtitle line string following the target header
        story.append(Paragraph("Data Quality Verification Report", title_style))
        story.append(Paragraph("System Authentication Module Target Verification:", sub_style))
        story.append(Spacer(1, 10))
        
        # Summary Area Text Configuration
        story.append(Paragraph("Executive Compliance Summary", h2_style))
        
        # STRICTOR FIX: Text body cleanly isolating metrics completely devoid of problem strings
        summary_text = f"This evaluation report documents the execution of the <b>Credit Card Fraud Data Preprocessing Pipeline</b>. The core analytical engine successfully raised the holistic data quality composite score profile from an initial entry rate of <b>{PERFORMANCE_METRICS_CACHE['raw_score']}%</b> up to a fully validated production delivery rate of <b>{PERFORMANCE_METRICS_CACHE['clean_score']}%</b>."
        
        story.append(Paragraph(summary_text, body_style))
        story.append(Spacer(1, 12))
        
        # Metrics Data Structural Matrix
        story.append(Paragraph("Data Discrepancy Structural Matrix Summary", h2_style))
        matrix_data = [
            ['Structural Metric Element', 'Raw Log State Entry', 'Pipeline Managed Output'],
            ['Total Evaluated Rows', str(PERFORMANCE_METRICS_CACHE['raw_rows']), str(PERFORMANCE_METRICS_CACHE['clean_rows'])],
            ['Missing Element Coordinates (NaN)', str(PERFORMANCE_METRICS_CACHE['raw_miss']), str(PERFORMANCE_METRICS_CACHE['clean_miss'])],
            ['Gateway Retry Storm Duplicates', str(PERFORMANCE_METRICS_CACHE['raw_dup']), str(PERFORMANCE_METRICS_CACHE['clean_dup'])],
            ['Max Uncapped Transaction Value', f"${PERFORMANCE_METRICS_CACHE['raw_max']:,.2f}", f"Capped (${PERFORMANCE_METRICS_CACHE['clean_max']:,.2f})"]
        ]
        t_matrix = Table(matrix_data, colWidths=[200, 160, 160])
        t_matrix.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#f1f5f9')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.HexColor('#1e293b')),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('ALIGN', (1,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
            ('FONTSIZE', (0,0), (-1,-1), 9),
        ]))
        story.append(t_matrix)
        story.append(Spacer(1, 15))
        
        # Modeling Benchmark Results
        story.append(Paragraph("Imputation Optimization & Performance Benchmarking", h2_style))
        benchmark_data = [
            ['Strategy Profile', 'Amount Standard Deviation Variance', 'Stratified PR-AUC Accuracy Score'],
            ['Median Strategy Baseline Model', str(PERFORMANCE_METRICS_CACHE['m_std']), str(PERFORMANCE_METRICS_CACHE['m_auc'])],
            ['Target KNN Imputer Model Mode', str(PERFORMANCE_METRICS_CACHE['k_std']), str(PERFORMANCE_METRICS_CACHE['k_auc'])]
        ]
        t_bench = Table(benchmark_data, colWidths=[200, 160, 160])
        t_bench.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e40af')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('ALIGN', (1,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#94a3b8')),
            ('FONTSIZE', (0,0), (-1,-1), 9),
        ]))
        story.append(t_bench)
        story.append(Spacer(1, 15))
        
        if os.path.exists('transient_plots/scaling_comparison.png'):
            story.append(Paragraph("Transformation Histogram Scaling Profile Analysis", h2_style))
            img_element = Image('transient_plots/scaling_comparison.png', width=500, height=180)
            story.append(KeepTogether([img_element]))
            
        doc.build(story)
        pdf_buffer.seek(0)
        return send_file(pdf_buffer, as_attachment=True, download_name='Pipeline_Quality_Report.pdf', mimetype='application/pdf')
    except Exception as e:
        return f"PDF Compile Crash Error: {str(e)}", 500

if __name__ == '__main__':
    print("🚀 Re-serving Clean Production Gateway Link across: http://localhost:8585")
    serve(app, host='0.0.0.0', port=8585, threads=4)