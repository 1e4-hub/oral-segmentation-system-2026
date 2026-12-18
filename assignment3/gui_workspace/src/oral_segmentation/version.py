"""交付版本与已冻结的跨模块接口标识。"""

from __future__ import annotations

APP_NAME = "OralSeg"
APP_VERSION = "1.0.0"
INTERFACE_VERSION = "v2"
DELIVERY_ID = "oralseg-win64-v1.0.0"

#: 公共病例对象 / 接口文档基线（破坏性变更必须升主版本）
CASE_MODEL_SCHEMA = "canonical36"
#: P3 预测报告 JSON schema
PREDICTION_SCHEMA = "oral-unified36-prediction-v1"
#: P2 预处理报告 JSON schema
PREPROCESS_SCHEMA = "oral-preprocess-report-v1"
#: P2 内置默认配方（PreprocessConfig()）指纹
DEFAULT_PREPROCESS_FINGERPRINT = "1e476abe1771ab8f"
#: 直接从发布权重 plans.json 读取的配方指纹（target_spacing 为 float32 0.30000001192092896）
RELEASE_PLANS_PREPROCESS_FINGERPRINT = "da0e29e8519ad233"


def version_info() -> dict[str, str | bool]:
    """可 JSON 序列化的版本信息（`OralSegCli version --json`）。"""
    from . import resources

    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "interface_version": INTERFACE_VERSION,
        "delivery_id": DELIVERY_ID,
        "case_model_schema": CASE_MODEL_SCHEMA,
        "prediction_report_schema": PREDICTION_SCHEMA,
        "preprocess_report_schema": PREPROCESS_SCHEMA,
        "default_preprocess_fingerprint": DEFAULT_PREPROCESS_FINGERPRINT,
        "release_plans_preprocess_fingerprint": RELEASE_PLANS_PREPROCESS_FINGERPRINT,
        "frozen": resources.is_frozen(),
        "bundle_root": str(resources.bundle_root()),
        "resource_root": str(resources.resource_root()),
        "writable_root": str(resources.writable_root()),
    }
