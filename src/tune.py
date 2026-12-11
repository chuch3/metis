import json

import optuna
import pandas as pd

from config import DEV_FILE, TRAIN_FILE
from train import train


def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 5e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    use_class_weights = trial.suggest_categorical("use_class_weights", [True, False])

    best_path, val_metrics = train(
        train_path=TRAIN_FILE,
        dev_path=DEV_FILE,
        lr=lr,
        batch_size=batch_size,
        use_class_weights=use_class_weights,
        epochs=3,  # Keep small for tuning and find best params first, then train more epochs
    )

    trial.set_user_attr("accuracy", val_metrics["accuracy"])
    trial.set_user_attr("per_class_f1", val_metrics["per_class_f1"])

    return val_metrics["macro_f1"]


# Create a persistent study
study = optuna.create_study(
    study_name="absa_mams_tuning",
    storage="sqlite:///optuna_absa.db",
    direction="maximize",
    load_if_exists=True,
)

study.optimize(objective, n_trials=20)

# Export comparison table
study.trials_dataframe().to_csv("results/optuna_trials.csv", index=False)

# Export performance comparisons with per-class metrics
rows = []
for t in study.trials:
    if t.state == optuna.trial.TrialState.COMPLETE:
        row = {
            **t.params,
            "macro_f1": t.value,
            "accuracy": t.user_attrs.get("accuracy"),
            "per_class_f1": t.user_attrs.get("per_class_f1"),
        }
        rows.append(row)
pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(
    "results/optuna_comparison.csv", index=False
)

# Save best parameters
with open("results/best_params.json", "w") as f:
    json.dump(study.best_params, f, indent=2)
