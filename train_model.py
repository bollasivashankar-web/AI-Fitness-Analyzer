import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib

from model_utils import MODEL_PATH, RAW_FEATURE_NAMES, build_feature_frame, save_metrics


DATA_PATH = "data/raw_pose_data.csv"
RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA_PATH)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Labels:")
    print(df["form_label"].value_counts())

    missing_features = [name for name in RAW_FEATURE_NAMES if name not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required pose columns: {missing_features[:5]}")

    X = build_feature_frame(df[RAW_FEATURE_NAMES])
    y = df["form_label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = [
        {
            "name": "extra_trees",
            "pipeline": Pipeline(
                [
                    (
                        "classifier",
                        ExtraTreesClassifier(
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    )
                ]
            ),
            "params": {
                "classifier__n_estimators": [300, 600],
                "classifier__max_depth": [None, 12, 24],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        },
        {
            "name": "random_forest",
            "pipeline": Pipeline(
                [
                    (
                        "classifier",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    )
                ]
            ),
            "params": {
                "classifier__n_estimators": [300, 600],
                "classifier__max_depth": [None, 12, 24],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        },
        {
            "name": "svm",
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "classifier__C": [0.5, 1, 3, 10],
                "classifier__gamma": ["scale", "auto"],
                "classifier__kernel": ["rbf"],
            },
        },
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = []

    for candidate in candidates:
        search = GridSearchCV(
            candidate["pipeline"],
            candidate["params"],
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        searches.append((candidate["name"], search))
        print(f"{candidate['name']} CV accuracy: {search.best_score_:.4f}")
        print("Best params:", search.best_params_)

    model_name, best_search = max(searches, key=lambda item: item[1].best_score_)
    best_model = best_search.best_estimator_

    predictions = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)

    print("\nSelected model:", model_name)
    print(f"Holdout accuracy: {test_accuracy:.4f}")
    print(classification_report(y_test, predictions))

    metrics = {
        "model_name": model_name,
        "cv_accuracy": round(float(best_search.best_score_), 4),
        "holdout_accuracy": round(float(test_accuracy), 4),
        "best_params": best_search.best_params_,
        "labels": sorted(y.unique().tolist()),
        "sample_count": int(len(df)),
        "feature_count": int(X.shape[1]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=sorted(y.unique())).tolist(),
    }

    save_metrics(metrics)

    joblib.dump(
        {
            "model": best_model,
            "feature_names": X.columns.tolist(),
            "metadata": metrics,
        },
        MODEL_PATH,
    )
    print(f"Model trained and saved successfully to {MODEL_PATH}.")


if __name__ == "__main__":
    main()
