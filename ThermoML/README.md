# ThermoML

**Machine Learning aplicado à termodinâmica de soluções**

Aplicação interativa para estudar a estabilidade local de uma solução binária regular. O projeto compara o critério termodinâmico calculado diretamente com a previsão de uma árvore de decisão.

## Pergunta do projeto

É possível treinar um classificador simples para aproximar a classificação de estabilidade local de uma solução binária, a partir de Ω, T e xB?

> O rótulo de referência é calculado pela equação termodinâmica. Portanto, o modelo de Machine Learning aprende a aproximar um critério conhecido; ele não substitui a física nem descobre uma nova lei.

## Modelo físico

D = ∂²Gm/∂xB² = -2Ω + RT(1/xB + 1/(1-xB))

- D > 0: estável localmente.
- D < 0: instável localmente.
- D = 0: limite espinodal.

Temperatura espinodal: Tesp = 2ΩxB(1-xB)/R, com R = 8,314 J mol⁻¹ K⁻¹.

## Faixas de parâmetros

| Grupo | Ω (J/mol) | T (K) | xB |
|---|---:|---:|---:|
| 1 | 6.000–9.000 | 300–600 | 0,02–0,50 |
| 2 | 9.000–12.000 | 600–900 | 0,50–0,98 |

Por padrão, são gerados 500 registros por grupo (1.000 no total), com semente fixa para reprodutibilidade.

## Como executar

Requer Python 3.10 ou superior. No terminal, dentro desta pasta:

    pip install -r requirements.txt
    streamlit run app.py

## Estrutura

- app.py: interface Streamlit.
- src/thermodynamics.py: equações e classificação física.
- src/dataset.py: geração reproduzível dos dados.
- src/model.py: treinamento e avaliação da árvore de decisão.
- tests/: testes automatizados dos cálculos.

## Avaliação

O conjunto é dividido em treino e teste (80/20), com estratificação e semente fixa. A aplicação exibe acurácia, métricas por classe, matriz de confusão, importância das variáveis e previsões individuais.

## Testes

Na pasta do projeto, execute:

    pytest

## Limitações

- Os dados são sintéticos e limitados às faixas de parâmetros do trabalho.
- O desempenho depende da amostragem e da complexidade da árvore.
- A classificação física é determinística; o ML é usado para estudo, comparação e interpretabilidade.
- Este protótipo não deve ser usado para decisões sobre materiais reais sem validação experimental e revisão do modelo físico.

## Tecnologias

Python · NumPy · Pandas · Scikit-learn · Streamlit · Matplotlib · Pytest
