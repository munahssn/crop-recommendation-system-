import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("dataset") / "Crop_recommendation.csv"
MODEL_PATH = Path("models") / "crop_recommendation_model.joblib"
CHART_PATH = Path("reports") / "confusion_matrix.png"
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
RANDOM_STATE = 42


def load_crop_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the crop dataset."""
    return pd.read_csv(data_path)


def split_features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features from the crop label we want to predict."""
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    return features, target


def build_model() -> Pipeline:
    """Create a reusable preprocessing and classifier pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    # the browser version (Pyodide) can't run parallel jobs
                    n_jobs=1 if sys.platform == "emscripten" else -1,
                ),
            ),
        ]
    )


def save_confusion_matrix(
    model: Pipeline,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    output_path: Path = CHART_PATH,
) -> None:
    """Save a confusion matrix chart showing prediction mistakes."""
    # Imported here so the web app (which never draws this chart) doesn't need them
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = sorted(test_target.unique())
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 12))

    ConfusionMatrixDisplay.from_estimator(
        model,
        test_features,
        test_target,
        labels=labels,
        xticks_rotation=90,
        cmap="Greens",
        ax=ax,
    )

    ax.set_title("Crop Recommendation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate() -> Pipeline:
    """Train the model, print evaluation metrics, and save the model."""
    data = load_crop_data()
    features, target = split_features_and_target(data)

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    model = build_model()
    model.fit(train_features, train_target)

    predictions = model.predict(test_features)
    accuracy = accuracy_score(test_target, predictions)

    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(test_target, predictions))

    save_confusion_matrix(model, test_features, test_target)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved confusion matrix to: {CHART_PATH}")

    return model


if __name__ == "__main__":
    train_and_evaluate()
