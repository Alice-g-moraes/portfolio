"""ThermoML — protótipo didático de estabilidade local."""
import sys
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

sys.path.insert(0, str(Path(__file__).parent))
from src.dataset import GROUPS, generate_dataset
from src.model import FEATURES, train_model
from src.thermodynamics import (
    R,
    classify_stability,
    second_derivative,
    spinodal_temperature,
)

st.set_page_config(page_title="ThermoML", page_icon="🧪", layout="wide")
st.title("ThermoML")
st.subheader("Aprendizado de máquina aplicado à termodinâmica de soluções")
st.markdown(
    "Explore a estabilidade local de uma solução binária regular e compare "
    "o critério calculado pela equação com a previsão de uma árvore de decisão."
)
st.info(
    "O modelo aprende a reproduzir rótulos calculados por uma equação conhecida. "
    "É uma demonstração didática, não uma descoberta de uma nova lei física."
)

group = st.sidebar.selectbox("Grupo do trabalho", list(GROUPS))
st.sidebar.caption("Os dados e o simulador respeitam somente as faixas deste grupo.")

@st.cache_data
def load_data(selected_group):
    # Gera 1.000 exemplos para cada faixa e usa somente a escolhida.
    all_groups = generate_dataset(samples_per_group=1000, random_state=42)
    group_data = all_groups.loc[all_groups["grupo"] == selected_group].copy()
    # D = 0 é o limite espinodal, não uma das duas classes binárias.
    return group_data.loc[group_data["D (J/mol)"] != 0].reset_index(drop=True)

@st.cache_resource
def load_model(data):
    return train_model(data, random_state=42)

data = load_data(group)
model, test_results, metrics = load_model(data)
limits = GROUPS[group]
tab_sim, tab_data, tab_model, tab_about = st.tabs(
    ["Simulador", "Dados", "Modelo e avaliação", "Fundamentação"]
)

with tab_sim:
    st.markdown("### Teste uma condição termodinâmica")
    c1, c2, c3 = st.columns(3)
    with c1:
        omega = st.slider(
            "Parâmetro de interação Ω (J/mol)",
            float(limits["omega"][0]), float(limits["omega"][1]),
            float(sum(limits["omega"]) / 2), step=100.0,
        )
    with c2:
        temperature = st.slider(
            "Temperatura T (K)",
            float(limits["temperature"][0]), float(limits["temperature"][1]),
            float(sum(limits["temperature"]) / 2), step=10.0,
        )
    with c3:
        x_b = st.slider(
            "Fração molar xB",
            float(limits["x_b"][0]), float(limits["x_b"][1]),
            float(sum(limits["x_b"]) / 2), step=0.01,
        )

    curvature = second_derivative(omega, temperature, x_b)
    physical_label = classify_stability(curvature)
    prediction = model.predict(pd.DataFrame([[omega, temperature, x_b]], columns=FEATURES))[0]
    spinodal = spinodal_temperature(omega, x_b)
    m1, m2, m3 = st.columns(3)
    m1.metric("D = ∂²Gm/∂xB²", f"{curvature:,.2f} J/mol")
    m2.metric("Classe pela equação", physical_label)
    m3.metric("Previsão da árvore", prediction)
    st.write(f"**Temperatura espinodal nesta composição:** {spinodal:,.2f} K")
    if abs(curvature) < 1.0:
        st.warning(
            "Este ponto está muito próximo do limite espinodal (|D| < 1 J/mol). "
            "A classe continua sendo atribuída pelo sinal de D; confira a precisão "
            "numérica antes de interpretar o resultado."
        )
    if physical_label == prediction:
        st.success("A previsão coincide com a classificação calculada pela equação.")
    else:
        st.warning("A árvore divergiu da classificação calculada neste ponto.")

with tab_data:
    st.markdown(f"### Dados sintéticos — {group}")
    st.caption(
        f"Faixas usadas: Ω = {limits['omega'][0]:,.0f}–{limits['omega'][1]:,.0f} J/mol; "
        f"T = {limits['temperature'][0]:,.0f}–{limits['temperature'][1]:,.0f} K; "
        f"xB = {limits['x_b'][0]:.2f}–{limits['x_b'][1]:.2f}. "
        "Amostragem reproduzível com semente 42."
    )
    near_zero_count = int((data["D (J/mol)"].abs() < 1.0).sum())
    a, b, c = st.columns(3)
    a.metric("Registros válidos", len(data))
    b.metric("Estáveis", int((data["estabilidade"] == "Estável").sum()))
    c.metric("Instáveis", int((data["estabilidade"] == "Instável").sum()))
    st.bar_chart(data["estabilidade"].value_counts())
    if near_zero_count:
        st.warning(
            f"{near_zero_count} valor(es) têm |D| < 1 J/mol. Permanecem classificados "
            "pelo sinal de D e devem ser conferidos com atenção por estarem perto do limite."
        )
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Baixar conjunto de dados (CSV)",
        data.to_csv(index=False).encode("utf-8"),
        file_name=f"thermoml_dados_{group.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

with tab_model:
    st.markdown("### Desempenho no conjunto de teste")
    st.caption("Divisão reproduzível: 80% para treino e 20% para teste, com semente 42.")
    st.metric("Acurácia", f"{metrics['accuracy']:.1%}")
    st.dataframe(pd.DataFrame(metrics["report"]).T.round(3), use_container_width=True)
    st.markdown("#### Matriz de confusão")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["classes"], columns=metrics["classes"])
    st.dataframe(cm, use_container_width=True)
    if len(metrics["classes"]) == 1:
        st.info(
            "Nesta faixa, os dados gerados contêm apenas uma classe. A acurácia descreve "
            "estes exemplos, mas não mede a capacidade de distinguir estabilidade de instabilidade."
        )
    st.markdown("#### Importância das variáveis")
    st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES).sort_values())
    st.markdown("#### Árvore de decisão")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(model, feature_names=FEATURES, class_names=model.classes_, filled=True,
              rounded=True, ax=ax, fontsize=8)
    st.pyplot(fig)
    st.markdown("#### Previsões no conjunto de teste")
    st.dataframe(test_results, use_container_width=True, hide_index=True)

    excel_buffer = BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        test_results.to_excel(writer, index=False, sheet_name="Previsões")
        pd.DataFrame(metrics["report"]).T.reset_index(names="Classe").to_excel(
            writer, index=False, sheet_name="Métricas"
        )
        cm.rename_axis("Classe real").to_excel(writer, sheet_name="Matriz de confusão")
    st.download_button(
        "Baixar resultados em Excel",
        data=excel_buffer.getvalue(),
        file_name=f"thermoml_resultados_{group.lower().replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab_about:
    st.markdown("### Modelo termodinâmico")
    st.latex(r"D = -2\Omega + RT\left(\frac{1}{x_B}+\frac{1}{1-x_B}\right)")
    st.markdown("- **D > 0:** estável localmente.\n- **D < 0:** instável localmente.\n- **D = 0:** limite espinodal; não entra como classe binária.")
    st.latex(r"T_{esp}=\frac{2\Omega x_B(1-x_B)}{R}")
    st.write(f"Constante dos gases: R = {R} J·mol⁻¹·K⁻¹.")
    st.markdown(
        "A classe de referência vem diretamente do sinal de D. O modelo não cria "
        "essa classe: ele aprende a aproximá-la a partir de Ω, T e xB. A árvore é "
        "limitada a profundidade 5 para facilitar a interpretação."
    )
    st.markdown(
        "Os resultados valem para os dados sintéticos e as faixas selecionadas. "
        "Uma acurácia alta não prova que o modelo substitui a equação."
    )
