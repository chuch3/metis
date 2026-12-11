import json
import os

import optuna
import pandas as pd

from config import DEV_FILE, TRAIN_FILE
from train import train


def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 5e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    use_class_weights = trial.suggest_categorical("use_class_weights", [True, False])
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.2)
    epochs = trial.suggest_int("epochs", 2, 4)

    best_path, val_metrics = train(
        train_path=TRAIN_FILE,
        dev_path=DEV_FILE,
        output_dir=f"./checkpoints/trial_{trial.number}",
        lr=lr,
        batch_size=batch_size,
        use_class_weights=use_class_weights,
        warmup_ratio=warmup_ratio,
        epochs=epochs,
        run_name=f"trial_{trial.number}",
    )
    trial.set_user_attr("best_path", best_path)
    trial.set_user_attr("accuracy", val_metrics["accuracy"])

    return val_metrics["macro_f1"]


def main():
    os.makedirs("results", exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name="absa_mams_tuning",
        storage="sqlite:///results/optuna_absa.db",
        direction="maximize",
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=20)

    study.trials_dataframe().to_csv("results/optuna_trials.csv", index=False)

    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append(
            {
                **t.params,
                "macro_f1": t.value,
                "accuracy": t.user_attrs.get("accuracy"),
                "dev_loss": t.user_attrs.get("dev_loss"),
                "best_path": t.user_attrs.get("best_path"),
            }
        )
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(
        "results/optuna_comparison.csv", index=False
    )

    with open("results/best_params.json", "w") as f:
        json.dump(
            {
                "best_trial": study.best_trial.number,
                "best_params": study.best_params,
                "best_macro_f1": study.best_value,
                "best_checkpoint": study.best_trial.user_attrs.get("best_path"),
            },
            f,
            indent=2,
        )

    print(f"Best trial #{study.best_trial.number}: macro_f1={study.best_value:.4f}")
    print(f"Best params: {study.best_params}")
    print(f"Best checkpoint: {study.best_trial.user_attrs.get('best_path')}")


if __name__ == "__main__":
    main()
