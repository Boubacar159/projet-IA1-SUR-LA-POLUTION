from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "pollution.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"


@dataclass
class AnalysisResults:
    data_types: Dict[str, str]
    shape: Dict[str, int]
    missing_values: Dict[str, int]
    imputation_strategy: str
    environmental_correlations: Dict[str, float]
    top_pollution_contributors: List[str]
    outlier_counts: Dict[str, int]
    pm_stats: Dict[str, Dict[str, float]]
    humidity_quality_correlation: float
    density_pm25_relationship: Dict[str, float]
    co_quartiles: Dict[str, float]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def compute_data_types(df: pd.DataFrame) -> Dict[str, str]:
    return {col: str(dtype) for col, dtype in df.dtypes.items()}


def compute_shape(df: pd.DataFrame) -> Dict[str, int]:
    rows, cols = df.shape
    return {"rows": int(rows), "columns": int(cols)}


def compute_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    return {col: int(count) for col, count in df.isna().sum().items()}


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=["number"]).columns
    imputed_df = df.copy()
    for col in numeric_cols:
        if imputed_df[col].isna().any():
            median_value = float(imputed_df[col].median())
            imputed_df[col].fillna(median_value, inplace=True)
    return imputed_df


def compute_environmental_correlations(df: pd.DataFrame) -> Dict[str, float]:
    target = df["Qualite_air"]
    correlations: Dict[str, float] = {}
    for col in df.columns:
        if col == "Qualite_air":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            coef, _ = spearmanr(df[col], target, nan_policy="omit")
            correlations[col] = float(coef)
    return correlations


def compute_top_pollution_contributors(df: pd.DataFrame) -> List[str]:
    pollutant_cols = ["PM2.5", "PM10"]
    candidate_cols = [col for col in df.columns if col not in pollutant_cols + ["Qualite_air"]]
    avg_correlations: Dict[str, float] = {}
    for col in candidate_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        corrs: List[float] = []
        for pollutant in pollutant_cols:
            if pollutant in df.columns:
                corr = df[[col, pollutant]].corr(method="pearson").iloc[0, 1]
                if pd.notna(corr):
                    corrs.append(float(abs(corr)))
        if corrs:
            avg_correlations[col] = float(np.mean(corrs))
    sorted_features = sorted(avg_correlations.items(), key=lambda item: item[1], reverse=True)
    return [feature for feature, _ in sorted_features[:3]]


def detect_outliers_iqr(series: pd.Series) -> int:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    mask = (series < lower_bound) | (series > upper_bound)
    return int(mask.sum())


def compute_outlier_counts(df: pd.DataFrame) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for col in ["PM2.5", "PM10"]:
        if col in df.columns:
            counts[col] = detect_outliers_iqr(df[col].dropna())
    return counts


def compute_pm_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for col in ["PM2.5", "PM10"]:
        if col in df.columns:
            series = df[col].dropna()
            stats[col] = {
                "mean": float(series.mean()),
                "median": float(series.median()),
                "std": float(series.std()),
            }
    return stats


def compute_density_pm25_relationship(df: pd.DataFrame) -> Dict[str, float]:
    density = df["Densite_population"]
    pm25 = df["PM2.5"]
    valid = density.notna() & pm25.notna()
    corr = float(density[valid].corr(pm25[valid], method="pearson"))
    slope, intercept = np.polyfit(density[valid], pm25[valid], 1)
    return {
        "correlation": corr,
        "slope": float(slope),
        "intercept": float(intercept),
    }


def compute_co_quartiles(df: pd.DataFrame) -> Dict[str, float]:
    series = df["CO"].dropna()
    return {
        "Q1": float(series.quantile(0.25)),
        "Q2": float(series.quantile(0.50)),
        "Q3": float(series.quantile(0.75)),
    }


def plot_histograms(df: pd.DataFrame) -> None:
    for col in ["PM2.5", "PM10"]:
        if col not in df.columns:
            continue
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], bins=30, kde=True, color="steelblue")
        plt.title(f"Distribution de {col}")
        plt.xlabel(col)
        plt.ylabel("Fréquence")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"hist_{col.replace('.', '').lower()}.png", dpi=150)
        plt.close()


def plot_boxplots(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[[col for col in ["PM2.5", "PM10"] if col in df.columns]])
    plt.title("Distribution des concentrations PM2.5 et PM10")
    plt.ylabel("Concentration (µg/m³)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "boxplot_pm.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_df = df.select_dtypes(include=["number"])
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", center=0)
    plt.title("Matrice de corrélation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "heatmap_correlations.png", dpi=150)
    plt.close()


def plot_scatter_relations(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="Humidity",
        y="Qualite_air",
        scatter_kws={"alpha": 0.4},
        line_kws={"color": "red"},
    )
    plt.title("Humidité vs Qualité de l'air")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "scatter_humidity_quality.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="Densite_population",
        y="PM2.5",
        scatter_kws={"alpha": 0.4},
        line_kws={"color": "red"},
    )
    plt.title("Densité de population vs PM2.5")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "scatter_density_pm25.png", dpi=150)
    plt.close()


def plot_quality_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(
        x="Qualite_air",
        data=df,
        hue="Qualite_air",
        palette="viridis",
        legend=False,
    )
    plt.title("Répartition des niveaux de qualité de l'air")
    plt.xlabel("Classe de qualité (0=Bonne, 3=Dangereuse)")
    plt.ylabel("Nombre d'observations")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "count_quality_levels.png", dpi=150)
    plt.close()


def generate_figures(df: pd.DataFrame) -> None:
    plot_histograms(df)
    plot_boxplots(df)
    plot_correlation_heatmap(df)
    plot_scatter_relations(df)
    plot_quality_distribution(df)


def run_analysis() -> AnalysisResults:
    ensure_output_dirs()
    df = load_data()

    data_types = compute_data_types(df)
    shape = compute_shape(df)
    missing_values = compute_missing_values(df)

    imputed_df = impute_missing_values(df)

    environmental_correlations = compute_environmental_correlations(imputed_df)
    top_pollution_contributors = compute_top_pollution_contributors(imputed_df)
    outlier_counts = compute_outlier_counts(imputed_df)
    pm_stats = compute_pm_stats(imputed_df)
    humidity_quality_correlation = environmental_correlations.get("Humidity", float("nan"))
    density_pm25_relationship = compute_density_pm25_relationship(imputed_df)
    co_quartiles = compute_co_quartiles(imputed_df)

    generate_figures(imputed_df)

    return AnalysisResults(
        data_types=data_types,
        shape=shape,
        missing_values=missing_values,
        imputation_strategy="Imputation par la médiane pour les variables numériques",
        environmental_correlations=environmental_correlations,
        top_pollution_contributors=top_pollution_contributors,
        outlier_counts=outlier_counts,
        pm_stats=pm_stats,
        humidity_quality_correlation=humidity_quality_correlation,
        density_pm25_relationship=density_pm25_relationship,
        co_quartiles=co_quartiles,
    )


def save_results(results: AnalysisResults) -> Path:
    import json

    ensure_output_dirs()
    output_path = OUTPUT_DIR / "analysis_summary.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results.__dict__, f, indent=2, ensure_ascii=False)
    return output_path


def main() -> None:
    results = run_analysis()
    output_path = save_results(results)
    print(f"Résumé d'analyse enregistré dans {output_path}")
    print("Figures enregistrées dans:", FIGURES_DIR)


if __name__ == "__main__":
    main()
