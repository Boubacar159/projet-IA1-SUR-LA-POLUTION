"""Application Streamlit interactive pour analyser la qualité de l'air."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image

from src.analysis_utils import (
    AnalysisResults,
    compute_co_quartiles,
    compute_data_types,
    compute_density_pm25_relationship,
    compute_environmental_correlations,
    compute_missing_values,
    compute_outlier_counts,
    compute_pm_stats,
    compute_shape,
    compute_top_pollution_contributors,
    impute_missing_values,
    load_data,
)

st.set_page_config(page_title="Analyse de la qualité de l'air", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

sns.set_theme(style="whitegrid")


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_data()


@st.cache_data(show_spinner=False)
def get_results() -> AnalysisResults:
    df = get_dataset()
    imputed_df = impute_missing_values(df)

    return AnalysisResults(
        data_types=compute_data_types(df),
        shape=compute_shape(df),
        missing_values=compute_missing_values(df),
        imputation_strategy="Imputation par la médiane pour l'ensemble des variables numériques",
        environmental_correlations=compute_environmental_correlations(imputed_df),
        top_pollution_contributors=compute_top_pollution_contributors(imputed_df),
        outlier_counts=compute_outlier_counts(imputed_df),
        pm_stats=compute_pm_stats(imputed_df),
        humidity_quality_correlation=compute_environmental_correlations(imputed_df).get(
            "Humidity", float("nan")
        ),
        density_pm25_relationship=compute_density_pm25_relationship(imputed_df),
        co_quartiles=compute_co_quartiles(imputed_df),
    )


def display_dataset_sample(df: pd.DataFrame) -> None:
    st.subheader("Aperçu du jeu de données")
    st.dataframe(df.head(50))

    st.markdown(
        "*Vous pouvez télécharger le jeu de données pour exploration locale :*"
    )
    st.download_button(
        label="Télécharger pollution.csv",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="pollution.csv",
        mime="text/csv",
    )


def display_data_profile(results: AnalysisResults) -> None:
    st.subheader("Profil du jeu de données")
    cols = st.columns(3)
    cols[0].metric("Nombre d'échantillons", results.shape["rows"])
    cols[1].metric("Nombre de variables", results.shape["columns"])

    missing_total = sum(results.missing_values.values())
    cols[2].metric("Valeurs manquantes", missing_total)

    with st.expander("Types de données"):
        st.write(pd.Series(results.data_types))

    with st.expander("Valeurs manquantes par variable"):
        st.write(pd.Series(results.missing_values))

    st.info(results.imputation_strategy)


def display_environmental_correlations(results: AnalysisResults) -> None:
    st.subheader("Corrélations avec la qualité de l'air")
    df_corr = pd.DataFrame(
        list(results.environmental_correlations.items()), columns=["Variable", "Corrélation"]
    ).sort_values(by="Corrélation", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=df_corr, x="Corrélation", y="Variable", palette="viridis", ax=ax)
    ax.set_xlim(-1, 1)
    ax.set_title("Corrélation de Spearman avec la qualité de l'air")
    st.pyplot(fig)

    st.markdown(
        "### Facteurs les plus corrélés\n"
        f"1. **{df_corr.iloc[0]['Variable']}**\n"
        f"2. **{df_corr.iloc[1]['Variable']}**\n"
        f"3. **{df_corr.iloc[2]['Variable']}**"
    )


def display_pm_stats(results: AnalysisResults) -> None:
    st.subheader("Statistiques descriptives PM2.5 / PM10")
    stats_df = pd.DataFrame(results.pm_stats).T
    stats_df.columns = ["Moyenne", "Médiane", "Écart-type"]
    st.table(stats_df.style.format("{:.2f}"))

    st.markdown(
        f"Corrélation humidité / qualité de l'air : **{results.humidity_quality_correlation:.3f}**"
    )
    st.markdown(
        "Relation densité de population / PM2.5 :\n"
        f"- Corrélation : **{results.density_pm25_relationship['correlation']:.3f}**\n"
        f"- Pente : **{results.density_pm25_relationship['slope']:.6f}**\n"
        f"- Ordonnée à l'origine : **{results.density_pm25_relationship['intercept']:.2f}**"
    )

    st.markdown(
        "Quartiles du CO (ppm) : "
        + ", ".join(
            f"{label} = **{value:.2f}**"
            for label, value in results.co_quartiles.items()
        )
    )


def display_outliers(results: AnalysisResults) -> None:
    st.subheader("Valeurs aberrantes")
    st.write(pd.Series(results.outlier_counts).rename("Nombre de valeurs aberrantes"))


def display_figures() -> None:
    st.subheader("Visualisations générées")
    if not FIGURES_DIR.exists():
        st.warning("Aucune figure trouvée. Exécutez d'abord analysis_utils.py pour les générer.")
        return

    figure_files = sorted(FIGURES_DIR.glob("*.png"))
    if not figure_files:
        st.warning("Aucune figure PNG disponible.")
        return

    cols = st.columns(2)
    for idx, figure_path in enumerate(figure_files):
        with cols[idx % 2]:
            image = Image.open(figure_path)
            st.image(image, caption=figure_path.name)


def main() -> None:
    st.title("Analyse de la qualité de l'air")
    st.caption("Institut Teccart - Projet d'analyse des facteurs environnementaux")

    df = get_dataset()
    results = get_results()

    st.sidebar.header("Filtrage")
    qualite_options = ["Tous"] + sorted(df["Qualite_air"].unique().tolist())
    selected_quality = st.sidebar.selectbox("Filtrer par niveau de qualité de l'air", qualite_options)

    if selected_quality != "Tous":
        filtered_df = df[df["Qualite_air"] == selected_quality]
        st.sidebar.write(f"Nombre d'observations : {len(filtered_df)}")
    else:
        filtered_df = df
        st.sidebar.write(f"Nombre d'observations : {len(df)}")

    display_dataset_sample(filtered_df)
    display_data_profile(results)
    display_environmental_correlations(results)
    display_pm_stats(results)
    display_outliers(results)
    display_figures()


if __name__ == "__main__":
    main()
