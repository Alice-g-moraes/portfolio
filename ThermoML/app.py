"""ThermoML — interactive stability explorer."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

sys.path.insert(0, str(Path(__file__).parent))
from src.dataset import GROUPS, generate_dataset
from src.model import FEATURES, train_model
from src.thermodynamics import second_derivative, spinodal_temperature, classify_stability

st.set_page_config(page_title="ThermoML", page_icon="🧪", layout="wide")
st.title("ThermoML")
st.subheader("Machine Learning aplicado à termodinâmica de soluções")
st.markdown("Explore a estabilidade local de uma solução binária regular e compare o critério termodinâmico com as previsões de uma árvore de decisão.")
st.info("O modelo aprende a reproduzir um rótulo calculado por uma equação conhecida. Ele é uma ferramenta didática de aproximação, não uma descoberta de uma nova lei física.")

@st.cache_data
def load_data():
    return generate_dataset(samples_per_group=500, random_state=42)

@st.cache_resource
def load_model(data):
    return train_model(data, random_state=42)

data = load_data()
model, test_results, metrics = load_model(data)
tab_sim, tab_data, tab_model, tab_about = st.tabs(["Simulador", "Dados", "Modelo e avaliação", "Fundamentação"])

with tab_sim:
    st.markdown("### Teste uma condição termodinâmica")
    group = st.selectbox("Faixa de parâmetros", list(GROUPS.keys()))
    limits = GROUPS[group]
    c1, c2, c3 = st.columns(3)
    with c1:
        omega = st.slider("Parâmetro de interação Ω (J/mol)", float(limits["omega"][0]), float(limits["omega"][1]), float(sum(limits["omega"]) / 2), step=100.0)
    with c2:
        temperature = st.slider("Temperatura T (K)", float(limits["temperature"][0]), float(limits["temperature"][1]), float(sum(limits["temperature"]) / 2), step=10.0)
    with c3:
        x_b = st.slider("Fração molar xB", float(limits["x_b"][0]), float(limits["x_b"][1]), float(sum(limits["x_b"]) / 2), step=0.01)
    curvature = second_derivative(omega, temperature, x_b)
    physical_label = classify_stability(curvature)
    prediction = model.predict(pd.DataFrame([[omega, temperature, x_b]], columns=FEATURES))[0]
    spinodal = spinodal_temperature(omega, x_b)
    m1, m2, m3 = st.columns(3)
    m1.metric("D = ∂²Gm/∂xB²", f"{curvature:,.2f} J/mol")
    m2.metric("Classificação física", physical_label)
    m3.metric("Previsão da árvore", prediction)
    st.write(f"**Temperatura espinodal para esta composição:** {spinodal:,.2f} K")
    if physical_label == prediction:
        st.success("A previsão do modelo coincide com o critério termodinâmico.")
    else:
        st.warning("O modelo divergiu do critério físico neste ponto. Isso pode ocorrer porque a árvore é uma aproximação.")

with tab_data:
    st.markdown("### Conjunto de dados sintético")
    a, b, c = st.columns(3)
    a.metric("Total de registros", len(data))
    b.metric("Grupo 1", int((data["grupo"] == "Grupo 1").sum()))
    c.metric("Grupo 2", int((data["grupo"] == "Grupo 2").sum()))
    st.bar_chart(data["estabilidade"].value_counts())
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button("Baixar dados em CSV", data.to_csv(index=False).encode("utf-8"), file_name="thermoml_dados.csv", mime="text/csv")

with tab_model:
    st.markdown("### Desempenho no conjunto de teste")
    st.metric("Acurácia", f"{metrics['accuracy']:.1%}")
    st.dataframe(pd.DataFrame(metrics["report"]).T.round(3), use_container_width=True)
    st.markdown("#### Matriz de confusão")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=metrics["classes"], columns=metrics["classes"])
    st.dataframe(cm, use_container_width=True)
    st.markdown("#### Importância das variáveis")
    st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES).sort_values())
    st.markdown("#### Árvore de decisão")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(model, feature_names=FEATURES, class_names=model.classes_, filled=True, rounded=True, ax=ax, fontsize=8)
    st.pyplot(fig)
    st.markdown("#### Previsões no conjunto de teste")
    st.dataframe(test_results, use_container_width=True, hide_index=True)
    excel_buffer = __import__("io").BytesIO()
    test_results.to_excel(excel_buffer, index=False, engine="openpyxl")
    st.download_button("Baixar previsões em Excel", data=excel_buffer.getvalue(), file_name="thermoml_previsoes.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tab_about:
    st.markdown("### Modelo termodinâmico")
    st.latex(r"D = -2\Omega + RT\left(\frac{1}{x_B}+\frac{1}{1-x_B}\right)")
    st.markdown("- **D > 0:** estável localmente.\n- **D < 0:** instável localmente.\n- **D = 0:** limite espinodal.")
    st.latex(r"T_{esp}=\frac{2\Omega x_B(1-x_B)}{R}")
    st.write("Constante dos gases: R = 8,314 J mol⁻¹ K⁻¹.")
    st.markdown("Os dados são gerados por amostragem uniforme dentro das faixas dos dois grupos do trabalho acadêmico. A divisão treino/teste é estratificada e reproduzível (80/20, semente 42). A profundidade da árvore é limitada para favorecer a interpretação.")
