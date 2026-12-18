"""Machine-learning pipeline and evaluation helpers."""
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURES = ["Omega (J/mol)", "T (K)", "xB"]
TARGET = "estabilidade"

def train_model(data, random_state: int = 42):
    """Treina árvore reproduzível e devolve modelo, previsões de teste e métricas."""
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.20,
        random_state=random_state, stratify=data[TARGET]
    )
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=model.classes_),
        "classes": list(model.classes_),
    }
    # Preserva grupo e D para que a planilha permita conferir cada previsão.
    results = data.loc[x_test.index, ["grupo", "D (J/mol)"]].copy()
    results[FEATURES] = x_test
    results["Classe de referência"] = y_test
    results["Previsão do modelo"] = predictions
    results["Acertou?"] = results["Classe de referência"] == results["Previsão do modelo"]
    results = results[
        ["grupo", *FEATURES, "D (J/mol)", "Classe de referência", "Previsão do modelo", "Acertou?"]
    ]
    return model, results.reset_index(drop=True), metrics
