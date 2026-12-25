"""Evaluation plots (Matplotlib). Chalayein: python plots.py
Saved test predictions parhta hai, model dobara train nahi karta."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # window nahi, sirf PNG
import matplotlib.pyplot as plt
import pandas as pd

MODELS = Path(__file__).resolve().parent / "models"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(MODELS / name, dpi=150)
    plt.close(fig)
    print("Saved", MODELS / name)


def main():
    res = pd.read_csv(MODELS / "test_predictions.csv")
    res["residual"] = res["target"] - res["prediction"]  # actual - predicted

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    left.scatter(res["prediction"], res["residual"], s=4, alpha=0.15)
    left.axhline(0, color="red", linestyle="--")
    left.set(title="Residuals vs predicted", xlabel="Predicted AQI", ylabel="Actual - predicted")
    right.hist(res["residual"], bins=60)
    right.axvline(0, color="red", linestyle="--")
    right.set(title=f"Residual spread (mean {res['residual'].mean():.1f})", xlabel="Residual", ylabel="Count")
    save(fig, "residual_plot.png")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(res["target"], res["prediction"], s=4, alpha=0.15)
    top = max(res["target"].max(), res["prediction"].max())
    ax.plot([0, top], [0, top], color="red", linestyle="--", label="Perfect prediction")
    mae = res["residual"].abs().mean()
    ax.set(title=f"Actual vs predicted (test MAE {mae:.1f})", xlabel="Actual AQI", ylabel="Predicted AQI")
    ax.legend()
    save(fig, "actual_vs_predicted.png")


if __name__ == "__main__":
    main()
