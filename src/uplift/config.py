"""Configuration management for Retention Campaign Optimizer.

Loads, validates, and provides typed access to project settings from YAML.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """Project-level metadata."""

    name: str = "retention-campaign-optimizer"
    random_seed: int = 42


@dataclass(frozen=True)
class PathsConfig:
    """Directory and file paths for raw/processed data and reports."""

    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    raw_data_file: Path = Path(
        "data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
    )
    reports_figures_dir: Path = Path("reports/figures")
    reports_tables_dir: Path = Path("reports/tables")
    feature_list_file: Path = Path("data/processed/feature_list.json")
    encoder_artifact_file: Path = Path("data/processed/encoder_pipeline.joblib")


@dataclass(frozen=True)
class DataConfig:
    """Data source URLs and mirrors."""

    url: str
    mirrors: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ColumnsConfig:
    """Column names and semantic definitions."""

    id_col: str = "customer_id"
    treatment_col: str = "treatment"
    churn_col: str = "churn"
    customer_value_col: str = "customer_value"
    customer_value_source: str = "history"
    raw_segment_col: str = "segment"
    raw_visit_col: str = "visit"
    raw_conversion_col: str = "conversion"
    raw_spend_col: str = "spend"
    post_treatment_cols: List[str] = field(default_factory=lambda: ["conversion", "spend"])
    raw_features: List[str] = field(
        default_factory=lambda: [
            "recency",
            "history_segment",
            "history",
            "mens",
            "womens",
            "zip_code",
            "newbie",
            "channel",
        ]
    )


@dataclass(frozen=True)
class RCTConfig:
    """Randomized Controlled Trial validation settings."""

    smd_threshold: float = 0.1
    significance_level: float = 0.05
    bootstrap_n: int = 2000
    primary_outcome: str = "visit"
    secondary_outcomes: List[str] = field(default_factory=lambda: ["conversion", "spend"])


@dataclass(frozen=True)
class SplitConfig:
    """Train/Val/Test split ratios and stratification targets."""

    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    stratify_cols: List[str] = field(default_factory=lambda: ["treatment", "churn"])


@dataclass(frozen=True)
class Config:
    """Master configuration dataclass containing all sub-configs."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    columns: ColumnsConfig
    rct: RCTConfig
    split: SplitConfig


def load_config(config_path: Optional[str | Path] = None) -> Config:
    """Load, validate, and return the application configuration.

    Args:
        config_path: Path to config.yaml. Defaults to 'configs/config.yaml'.

    Returns:
        Validated Config dataclass instance.

    Raises:
        FileNotFoundError: If the configuration file is missing.
        ValueError: If configuration values fail validation checks.
    """
    if config_path is None:
        candidates = [
            Path("configs/config.yaml"),
            Path(__file__).resolve().parent.parent.parent / "configs" / "config.yaml",
        ]
        for c in candidates:
            if c.exists():
                config_path = c
                break
        if config_path is None:
            raise FileNotFoundError(
                "Configuration file not found in candidates: configs/config.yaml"
            )
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    split_raw = raw.get("split", {})
    train_r = float(split_raw.get("train_ratio", 0.60))
    val_r = float(split_raw.get("val_ratio", 0.20))
    test_r = float(split_raw.get("test_ratio", 0.20))
    if not abs((train_r + val_r + test_r) - 1.0) < 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got train={train_r}, val={val_r}, test={test_r} (sum={train_r + val_r + test_r})"
        )

    cols_raw = raw.get("columns", {})
    val_src = cols_raw.get("customer_value_source", "history")
    if val_src not in ("history", "spend"):
        raise ValueError(f"customer_value_source must be 'history' or 'spend', got {val_src}")

    paths_raw = raw.get("paths", {})
    paths = PathsConfig(
        raw_data_dir=Path(paths_raw.get("raw_data_dir", "data/raw")),
        processed_data_dir=Path(paths_raw.get("processed_data_dir", "data/processed")),
        raw_data_file=Path(
            paths_raw.get(
                "raw_data_file",
                "data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
            )
        ),
        reports_figures_dir=Path(paths_raw.get("reports_figures_dir", "reports/figures")),
        reports_tables_dir=Path(paths_raw.get("reports_tables_dir", "reports/tables")),
        feature_list_file=Path(
            paths_raw.get("feature_list_file", "data/processed/feature_list.json")
        ),
        encoder_artifact_file=Path(
            paths_raw.get("encoder_artifact_file", "data/processed/encoder_pipeline.joblib")
        ),
    )

    proj_raw = raw.get("project", {})
    project = ProjectConfig(
        name=str(proj_raw.get("name", "retention-campaign-optimizer")),
        random_seed=int(proj_raw.get("random_seed", 42)),
    )

    data_raw = raw.get("data", {})
    data = DataConfig(
        url=str(data_raw.get("url", "")),
        mirrors=list(data_raw.get("mirrors", [])),
    )

    columns = ColumnsConfig(
        id_col=str(cols_raw.get("id_col", "customer_id")),
        treatment_col=str(cols_raw.get("treatment_col", "treatment")),
        churn_col=str(cols_raw.get("churn_col", "churn")),
        customer_value_col=str(cols_raw.get("customer_value_col", "customer_value")),
        customer_value_source=val_src,
        raw_segment_col=str(cols_raw.get("raw_segment_col", "segment")),
        raw_visit_col=str(cols_raw.get("raw_visit_col", "visit")),
        raw_conversion_col=str(cols_raw.get("raw_conversion_col", "conversion")),
        raw_spend_col=str(cols_raw.get("raw_spend_col", "spend")),
        post_treatment_cols=list(cols_raw.get("post_treatment_cols", ["conversion", "spend"])),
        raw_features=list(
            cols_raw.get(
                "raw_features",
                [
                    "recency",
                    "history_segment",
                    "history",
                    "mens",
                    "womens",
                    "zip_code",
                    "newbie",
                    "channel",
                ],
            )
        ),
    )

    rct_raw = raw.get("rct", {})
    rct = RCTConfig(
        smd_threshold=float(rct_raw.get("smd_threshold", 0.1)),
        significance_level=float(rct_raw.get("significance_level", 0.05)),
        bootstrap_n=int(rct_raw.get("bootstrap_n", 2000)),
        primary_outcome=str(rct_raw.get("primary_outcome", "visit")),
        secondary_outcomes=list(rct_raw.get("secondary_outcomes", ["conversion", "spend"])),
    )

    split = SplitConfig(
        train_ratio=train_r,
        val_ratio=val_r,
        test_ratio=test_r,
        stratify_cols=list(split_raw.get("stratify_cols", ["treatment", "churn"])),
    )

    return Config(
        project=project,
        paths=paths,
        data=data,
        columns=columns,
        rct=rct,
        split=split,
    )
