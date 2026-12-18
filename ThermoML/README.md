# ThermoML

**Aprendizado de máquina aplicado à termodinâmica de soluções**

Aplicação didática para explorar a estabilidade local de uma solução binária regular. A classificação física vem da equação termodinâmica; a árvore de decisão aprende a aproximar essa classificação.

## O que a aplicação faz

1. Permite selecionar o grupo do trabalho e usa somente as faixas atribuídas a ele.
2. Gera 1.000 combinações reproduzíveis de Ω, T e xB.
3. Calcula D e define os rótulos pelo sinal do resultado.
4. Separa os dados em treino e teste (80/20), treina uma árvore de decisão e apresenta métricas.
5. Permite baixar os dados em CSV e as previsões, métricas e matriz de confusão em Excel.

## Modelo físico e faixas

D = ∂²Gm/∂xB² = -2Ω + RT(1/xB + 1/(1-xB))

R = 8,314 J·mol⁻¹·K⁻¹. Ω está em J/mol, T em K e 0 < xB < 1.

- D > 0: estável localmente.
- D < 0: instável localmente.
- D = 0: limite espinodal, não usado como classe binária.

| Grupo | Ω (J/mol) | T (K) | xB |
|---|---:|---:|---:|
| 1 | 6.000–9.000 | 300–600 | 0,02–0,50 |
| 2 | 9.000–12.000 | 600–900 | 0,50–0,98 |

Valores com |D| < 1 J/mol são sinalizados para conferência. A classificação continua sendo feita pelo sinal de D, como pede o critério.

## Como executar

Requer Python 3.10 ou superior. No terminal, dentro desta pasta:

    python -m venv .venv

Ative o ambiente virtual e instale as dependências:

    pip install -r requirements.txt
    streamlit run app.py

A aplicação abre no navegador. Selecione o grupo na barra lateral.

## Estrutura

- app.py: interface, simulador, visualizações e downloads.
- src/thermodynamics.py: equações e classificação física.
- src/dataset.py: geração reproduzível dos dados.
- src/model.py: treinamento e avaliação da árvore.
- notebooks/ThermoML_explicado.ipynb: roteiro acadêmico comentado.

## Entregas e limitações

O notebook apresenta geração de dados, conferência manual de um cálculo, treinamento e avaliação. A aplicação exporta previsões de teste com grupo, entradas, D, classe de referência, previsão e acerto; o Excel também contém métricas e matriz de confusão.

Os dados são sintéticos e restritos às faixas do trabalho. Se os dados de um grupo contiverem apenas uma classe, a aplicação informa que a acurácia não avalia a capacidade de distinguir as duas classes. O modelo é didático e não substitui a equação física.

## Tecnologias

Python · NumPy · Pandas · Scikit-learn · Streamlit · Matplotlib · OpenPyXL
