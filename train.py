import os
import joblib
import mlflow
import mlflow.sklearn
import optuna

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# =========================================================
# 1. LOAD IRIS DATASET
# =========================================================

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================================
# 2. CONNECT TO MLFLOW
# =========================================================

mlflow.set_tracking_uri(
    "http://localhost:5000"
)

mlflow.set_experiment(
    "Iris_Optuna_Experiment"
)


# =========================================================
# 3. OPTUNA OBJECTIVE FUNCTION
# =========================================================

def objective(trial):

    # -----------------------------------------------------
    # Hyperparameters that Optuna will search
    # -----------------------------------------------------

    n_estimators = trial.suggest_int(
        "n_estimators",
        50,
        200
    )

    max_depth = trial.suggest_int(
        "max_depth",
        2,
        10
    )

    min_samples_split = trial.suggest_int(
        "min_samples_split",
        2,
        10
    )

    # -----------------------------------------------------
    # Create Random Forest
    # -----------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )

    # -----------------------------------------------------
    # Train model
    # -----------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Make predictions
    # -----------------------------------------------------

    predictions = model.predict(
        X_test
    )

    # -----------------------------------------------------
    # Calculate accuracy
    # -----------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # -----------------------------------------------------
    # Log Optuna trial in MLflow
    # -----------------------------------------------------

    with mlflow.start_run(
        nested=True,
        run_name=f"Optuna_Trial_{trial.number}"
    ):

        mlflow.log_param(
            "n_estimators",
            n_estimators
        )

        mlflow.log_param(
            "max_depth",
            max_depth
        )

        mlflow.log_param(
            "min_samples_split",
            min_samples_split
        )

        mlflow.log_metric(
            "accuracy",
            accuracy
        )

        mlflow.set_tag(
            "optimization",
            "Optuna"
        )

    print(
        f"Trial {trial.number}: "
        f"accuracy={accuracy:.4f}"
    )

    return accuracy


# =========================================================
# 4. START MAIN MLFLOW RUN
# =========================================================

with mlflow.start_run(
    run_name="Best_Iris_RandomForest"
):

    # -----------------------------------------------------
    # MLflow tags
    # -----------------------------------------------------

    mlflow.set_tag(
        "model",
        "RandomForest"
    )

    mlflow.set_tag(
        "optimizer",
        "Optuna"
    )

    mlflow.set_tag(
        "dataset",
        "Iris"
    )

    # =====================================================
    # 5. CREATE OPTUNA STUDY
    # =====================================================

    study = optuna.create_study(
        direction="maximize"
    )

    # -----------------------------------------------------
    # Run 10 Optuna trials
    # -----------------------------------------------------

    study.optimize(
        objective,
        n_trials=10
    )

    # =====================================================
    # 6. GET BEST PARAMETERS
    # =====================================================

    best_params = study.best_params

    best_accuracy = study.best_value

    print("\n================================")
    print("BEST OPTUNA PARAMETERS")
    print("================================")

    print(best_params)

    print("\nBest Accuracy:")
    print(best_accuracy)

    # =====================================================
    # 7. TRAIN FINAL MODEL
    # =====================================================

    final_model = RandomForestClassifier(
        **best_params,
        random_state=42
    )

    final_model.fit(
        X_train,
        y_train
    )

    # =====================================================
    # 8. FINAL PREDICTION
    # =====================================================

    predictions = final_model.predict(
        X_test
    )

    final_accuracy = accuracy_score(
        y_test,
        predictions
    )

    final_f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    # =====================================================
    # 9. LOG BEST PARAMETERS TO MLFLOW
    # =====================================================

    mlflow.log_params(
        best_params
    )

    mlflow.log_metric(
        "final_accuracy",
        final_accuracy
    )

    mlflow.log_metric(
        "final_f1_score",
        final_f1
    )

    # =====================================================
    # 10. LOG FINAL MODEL TO MLFLOW
    # =====================================================

    mlflow.sklearn.log_model(
        final_model,
        name="iris_random_forest"
    )

    # =====================================================
    # 11. SAVE MODEL LOCALLY FOR FLASK
    # =====================================================

    os.makedirs(
        "models",
        exist_ok=True
    )

    model_path = "models/iris_model.pkl"

    joblib.dump(
        final_model,
        model_path
    )

    # =====================================================
    # 12. PRINT FINAL RESULTS
    # =====================================================

    print("\n================================")
    print("FINAL MODEL RESULTS")
    print("================================")

    print(
        f"Final Accuracy: {final_accuracy:.4f}"
    )

    print(
        f"Final F1 Score: {final_f1:.4f}"
    )

    print(
        f"\nLocal model saved to: {model_path}"
    )

    print(
        "\nModel logged successfully in MLflow."
    )