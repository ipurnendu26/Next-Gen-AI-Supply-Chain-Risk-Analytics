import logging

from data_fetching import RealtimeIngestion
from preprocessing import DataCleaner, FeatureEngineer, EmbeddingsPreparer
from analysis import (
    RiskAssessment,
    SupplierMonitoring,
    LogisticsTracking,
    MarketAnalysis,
    AnomalyDetection,
    Forecasting
)
from aggregation import Coordinator, Validator, Recommendations
from output import Alerts, ReportGenerator, HistoricalLogger

logger = logging.getLogger(__name__)

def fetch_data_node(state, config=None):
    """Fetch raw data from all sources"""
    ingestion = RealtimeIngestion()
    raw_data = ingestion.fetch_all_data(config=config)
    quality = ingestion.validate_data_quality(raw_data)
    logger.info(f"Data quality report: {quality}")
    state.raw_data = raw_data

def preprocess_node(state, config=None):
    """Clean raw data, engineer features, prepare embeddings"""
    cleaner = DataCleaner()
    features_eng = FeatureEngineer()
    embedder = EmbeddingsPreparer()
    
    cleaned = cleaner.clean_all_data(state.raw_data)
    feats = features_eng.engineer_all_features(cleaned)
    embeds = embedder.prepare_embeddings({**feats, "news_data": cleaned.get("news_data", [])})

    state.cleaned_data = cleaned
    state.features = feats
    state.embeddings = embeds

def analysis_node(state, config=None):
    """Perform all analyses"""
    risk = RiskAssessment()
    suppliers = SupplierMonitoring()
    logistics = LogisticsTracking()
    market = MarketAnalysis()
    anomaly = AnomalyDetection()
    forecast = Forecasting()
    
    analysis_results = {}
    analysis_results["risk_assessment"] = risk.assess_overall_risk(state.features)
    analysis_results["supplier_monitoring"] = suppliers.analyze_suppliers(state.features.get("supplier_features", {}))
    analysis_results["logistics_tracking"] = logistics.analyze_logistics(state.features.get("logistics_features", {}))
    analysis_results["market_analysis"] = market.assess_market_conditions(state.features.get("finance_features", {}))
    analysis_results["anomaly_detection"] = anomaly.detect_anomalies(state.features.get("feature_vector"))
    analysis_results["forecasting"] = {}  # integrate actual history + forecast
    
    state.analysis_results = analysis_results

def aggregation_node(state, config=None):
    """Aggregate analysis results into a unified score and generate recommendations"""
    coordinator = Coordinator()
    validator = Validator()
    recs = Recommendations()

    aggregated = coordinator.aggregate_results(state.analysis_results)
    validated = validator.validate(
        aggregated["overall_probability"],
        [h["overall_probability"] for h in coordinator.history]
    )
    recommended = recs.generate(aggregated)

    state.aggregated_result = validated
    state.recommendations = recommended

def output_node(state, config=None):
    """Send alerts, save report, log history"""
    alerts = Alerts()
    reporter = ReportGenerator()
    history = HistoricalLogger()

    score = state.aggregated_result.get("adjusted_score", 0.0)
    if score >= 0.7:
        alerts.send_slack_alert(f"⚠ CRITICAL RISK: {score}")
    
    html_report = reporter.generate_html_report(state.aggregated_result, state.recommendations)
    logger.info("Generated HTML report for dashboard or sending via email.")

    history.log_result(state.to_dict())
