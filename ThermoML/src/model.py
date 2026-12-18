"""Machine-learning pipeline and evaluation helpers."""
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURES = ["Omega (J/mol)", "T (K)", "xB"]
TARGET = "estabilidade"

def train_model(data, random_state: int = 42):
    """Train a reproducible decision tree and return model, test data and metrics."""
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
    results = x_test.copy()
    results["Classe real"] = y_test
    results["Previsão ML"] = predictions
    results["Acertou?"] = results["Classe real"] == results["Previsão ML"]
    return model, results.reset_index(drop=True), metrics
