"""Flask application for Lab Monitoring System with ML predictions."""

from __future__ import annotations

import os
import json
from pathlib import Path
from datetime import datetime
from typing import Any

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Import your existing ML modules
from src.data_loader import load_csv
from src.predict_xgb import load_xgb_model

app = Flask(__name__, static_folder='Front End', static_url_path='')
CORS(app)

# Configuration
DATA_DIR = Path(__file__).parent / 'data'
MODELS_DIR = Path(__file__).parent / 'models'
METRICS_CONFIG_FILE = Path(__file__).parent / 'config' / 'metrics.json'
XGB_MODEL_PATH = MODELS_DIR / 'xgb_model.json'
BILSTM_MODEL_PATH = MODELS_DIR / 'bilstm.h5'
XGB_METADATA_PATH = MODELS_DIR / 'xgb_metadata.json'
MODEL_FEATURE_COLUMNS = [
    'metric_1',
    'metric_2',
    'metric_3',
    'cpu_usage',
    'battery_level',
    'network_latency',
    'packet_loss',
    'uptime_hours',
    'workload_intensity',
]

# Global variables for models and data
xgb_model = None
xgb_metadata: dict[str, Any] = {}
metrics_config = None
current_data = None


def load_metrics_config():
    """Load metrics configuration from JSON."""
    if METRICS_CONFIG_FILE.exists():
        with open(METRICS_CONFIG_FILE, 'r') as f:
            return json.load(f)
    else:
        # Default configuration
        return {
            "metrics": [
                {
                    "name": "metric_1",
                    "label": "Equipment Health",
                    "description": "Overall equipment health status",
                    "type": "health",
                    "scoring": "ideal_range",
                    "ideal_min": 40,
                    "ideal_max": 80,
                    "good_threshold": 60,
                    "bad_threshold": 30
                },
                {
                    "name": "metric_2",
                    "label": "Resource Utilization",
                    "description": "Resource usage percentage",
                    "type": "utilization",
                    "scoring": "lower_is_better",
                    "good_threshold": 50,
                    "bad_threshold": 85
                },
                {
                    "name": "metric_3",
                    "label": "System Stability",
                    "description": "System stability indicator",
                    "type": "stability",
                    "scoring": "higher_is_better",
                    "good_threshold": 70,
                    "bad_threshold": 30
                }
            ]
        }


def init_models():
    """Initialize ML models on startup."""
    global xgb_model, xgb_metadata
    try:
        xgb_model = load_xgb_model(str(MODELS_DIR / 'xgb_model.json'))
        app.logger.info("✓ XGBoost model loaded successfully")
    except Exception as e:
        app.logger.warning(f"⚠ Could not load XGBoost model: {e}")
        xgb_model = None

    if XGB_METADATA_PATH.exists():
        try:
            with open(XGB_METADATA_PATH, 'r', encoding='utf-8') as metadata_file:
                xgb_metadata = json.load(metadata_file)
        except Exception as e:
            app.logger.warning(f"⚠ Could not load XGBoost metadata: {e}")
            xgb_metadata = {}
    else:
        xgb_metadata = {}


def load_data(csv_path: str | Path | None = None):
    """Load the data CSV file."""
    global current_data
    if csv_path is None:
        csv_path = DATA_DIR / 'IoT_Failure_Prediction_Mapped.csv'
    
    try:
        current_data = pd.read_csv(csv_path)
        return current_data
    except Exception as e:
        app.logger.error(f"Error loading data: {e}")
        return None


def enrich_with_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach model-backed prediction columns when the required features exist."""
    enriched = df.copy()
    xgb_threshold = float(xgb_metadata.get('threshold', 0.5) or 0.5)

    has_model_features = all(column in enriched.columns for column in MODEL_FEATURE_COLUMNS)
    if xgb_model is not None and has_model_features:
        features = enriched[MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors='coerce').fillna(0.0)
        probabilities = xgb_model.predict_proba(features)[:, 1]
        enriched['failure_risk'] = probabilities.astype(float)
        enriched['will_fail_predicted'] = (enriched['failure_risk'] >= xgb_threshold).astype(int)
        enriched['prediction_source'] = 'xgboost'
        enriched['prediction_threshold'] = xgb_threshold
        return enriched

    if 'will_fail_24h' in enriched.columns:
        numeric_target = pd.to_numeric(enriched['will_fail_24h'], errors='coerce').fillna(0.0)
        enriched['failure_risk'] = numeric_target.astype(float)
        enriched['will_fail_predicted'] = (numeric_target > 0).astype(int)
        enriched['prediction_source'] = 'label_fallback'
        enriched['prediction_threshold'] = 0.5
    else:
        enriched['failure_risk'] = None
        enriched['will_fail_predicted'] = None
        enriched['prediction_source'] = 'unavailable'
        enriched['prediction_threshold'] = None

    return enriched


# Initialize on startup
@app.before_request
def startup():
    """Run initialization once."""
    if not getattr(app, '_monitoring_initialized', False):
        init_models()
        load_data()
        global metrics_config
        metrics_config = load_metrics_config()
        setattr(app, '_monitoring_initialized', True)


# ============================================================================
# Static Routes
# ============================================================================

@app.route('/')
def serve_dashboard():
    """Serve the main dashboard."""
    return send_from_directory('Front End', 'dashboard.html')


@app.route('/styles.css')
def serve_styles():
    """Serve CSS file."""
    return send_from_directory('Front End', 'styles.css')


@app.route('/dashboard_api.js')
def serve_dashboard_script():
    """Serve the API-backed dashboard JavaScript."""
    return send_from_directory('Front End', 'dashboard_standalone.js')


@app.route('/dashboard.js')
def serve_old_dashboard_script():
    """Serve the current dashboard JavaScript."""
    return serve_dashboard_script()


@app.route('/<path:path>')
def serve_static(path):
    """Serve other static files from Front End directory."""
    try:
        return send_from_directory('Front End', path)
    except:
        return jsonify({"error": f"File not found: {path}"}), 404


# ============================================================================
# API Routes - Configuration
# ============================================================================

@app.route('/api/config/metrics', methods=['GET'])
def get_metrics_config():
    """Get metrics configuration."""
    return jsonify(metrics_config)


@app.route('/api/config/assets', methods=['GET'])
def get_assets_config():
    """Get assets configuration."""
    assets_config = {
        "assets": [
            {
                "id": "PERIPHERAL_01",
                "name": "Peripheral 01",
                "description": "Lab Equipment 1",
                "status": "active"
            },
            {
                "id": "ASSET_02",
                "name": "Asset 02",
                "description": "Lab Equipment 2",
                "status": "active"
            },
            {
                "id": "MONITOR_01",
                "name": "Monitor 01",
                "description": "Lab Equipment 3",
                "status": "active"
            },
            {
                "id": "PRINTER_01",
                "name": "Printer 01",
                "description": "Lab Equipment 4",
                "status": "active"
            },
            {
                "id": "ROUTER_01",
                "name": "Router 01",
                "description": "Lab Equipment 5",
                "status": "active"
            }
        ]
    }
    return jsonify(assets_config)


# ============================================================================
# API Routes - Data & Predictions
# ============================================================================

@app.route('/api/data/logs', methods=['GET'])
def get_logs():
    """Get all logs with predictions."""
    if current_data is None:
        load_data()
    
    if current_data is None:
        return jsonify({"error": "No data loaded"}), 500
    
    df = enrich_with_predictions(current_data)
    
    # Convert to JSON-serializable format
    return jsonify({
        "count": len(df),
        "data": df.to_dict(orient='records')
    })


@app.route('/api/data/asset/<asset_id>', methods=['GET'])
def get_asset_logs(asset_id):
    """Get logs for a specific asset."""
    if current_data is None:
        load_data()
    if current_data is None:
        return jsonify({"error": "No data loaded"}), 500
    
    df = current_data[current_data['asset_id'] == asset_id].copy()
    
    if df.empty:
        return jsonify({"error": f"No data for asset {asset_id}"}), 404
    
    df = enrich_with_predictions(df)
    
    return jsonify({
        "asset_id": asset_id,
        "count": len(df),
        "data": df.to_dict(orient='records')
    })


@app.route('/api/predictions/latest', methods=['GET'])
def get_latest_predictions():
    """Get latest predictions for all assets."""
    if current_data is None:
        load_data()
    if current_data is None:
        return jsonify({"error": "No data loaded"}), 500
    
    df = enrich_with_predictions(current_data)
    
    latest = df.sort_values('timestamp').groupby('asset_id').tail(1)
    
    return jsonify({
        "timestamp": datetime.now().isoformat(),
        "predictions": latest[['timestamp', 'asset_id', 'metric_1', 'metric_2', 'metric_3', 
                               'will_fail_24h', 'will_fail_predicted', 'failure_risk', 'prediction_source']].to_dict(orient='records')
    })


@app.route('/api/predictions/summary', methods=['GET'])
def get_prediction_summary():
    """Get summary statistics of predictions."""
    if current_data is None:
        load_data()
    if current_data is None:
        return jsonify({"error": "No data loaded"}), 500
    
    df = enrich_with_predictions(current_data)
    
    summary = {
        "total_records": len(df),
        "unique_assets": df['asset_id'].nunique(),
        "timestamp_range": {
            "start": str(df['timestamp'].min()),
            "end": str(df['timestamp'].max())
        },
        "metric_stats": {}
    }
    
    for metric in ['metric_1', 'metric_2', 'metric_3']:
        if metric in df.columns:
            summary["metric_stats"][metric] = {
                "mean": float(df[metric].mean()),
                "std": float(df[metric].std()),
                "min": float(df[metric].min()),
                "max": float(df[metric].max())
            }
    
    if 'will_fail_24h' in df.columns:
        summary["failure_rate"] = float(pd.to_numeric(df['will_fail_24h'], errors='coerce').fillna(0.0).mean())

    numeric_risk = pd.to_numeric(df['failure_risk'], errors='coerce').fillna(0.0)
    summary["failure_risk_stats"] = {
        "mean_risk": float(numeric_risk.mean()),
        "high_risk_count": int((numeric_risk >= 0.5).sum()),
        "failure_count": int((numeric_risk >= 0.8).sum()),
        "prediction_source": str(df['prediction_source'].mode().iloc[0]) if 'prediction_source' in df.columns and not df['prediction_source'].dropna().empty else 'unavailable',
    }
    
    return jsonify(summary)


# ============================================================================
# API Routes - Data Management (for later)
# ============================================================================

@app.route('/api/data/upload', methods=['POST'])
def upload_data():
    """Upload a new CSV file for predictions."""
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not file.filename or not file.filename.endswith('.csv'):
        return jsonify({"error": "File must be CSV"}), 400
    
    try:
        filename = f"uploaded_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = DATA_DIR / filename
        file.save(filepath)
        
        # Load the new data
        load_data(filepath)
        
        return jsonify({
            "message": "File uploaded successfully",
            "filename": filename,
            "records": len(current_data) if current_data is not None else 0
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": xgb_model is not None,
        "xgb_runtime_loaded": xgb_model is not None,
        "xgb_artifact_exists": XGB_MODEL_PATH.exists(),
        "xgb_threshold": float(xgb_metadata.get('threshold', 0.5) or 0.5),
        "bilstm_artifact_exists": BILSTM_MODEL_PATH.exists(),
        "model_feature_columns": MODEL_FEATURE_COLUMNS,
        "data_loaded": current_data is not None,
        "data_records": len(current_data) if current_data is not None else 0
    })


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=int(os.getenv('PORT', '5000')))
