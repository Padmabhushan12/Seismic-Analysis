import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

@dataclass
class Config:
    target_periods: List[float]
    features: List[str]
    event_col: str = "event_id"


def load_dataset(path: Path, cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(cfg.features + [cfg.event_col, "Mw", "Rjb", "Vs30"])
    required.update([f"SA_T{p}" for p in cfg.target_periods])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df.dropna(subset=list(required)).copy()


def plot_distributions(df: pd.DataFrame, cfg: Config, outdir: Path) -> None:
    sns.set(style="whitegrid")
    plt.figure(figsize=(7, 5))
    plt.scatter(df["Mw"], df["Rjb"], alpha=0.35, s=14)
    plt.xlabel("Mw")
    plt.ylabel("Rjb (km)")
    plt.title("M-R Distribution")
    plt.tight_layout()
    plt.savefig(outdir / "mr_distribution.png", dpi=200)
    plt.close()

    cols = cfg.features + [f"SA_T{p}" for p in cfg.target_periods]
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes = np.ravel(axes)
    for i, c in enumerate(cols):
        sns.histplot(df[c], kde=True, ax=axes[i])
        axes[i].set_title(c)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Input/Output Histograms", y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "histograms_inputs_outputs.png", dpi=200)
    plt.close(fig)


def build_ann(input_dim: int, output_dim: int, units: int, dropout: float, lr: float) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(units, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(units // 2, activation="relu"),
        tf.keras.layers.Dense(output_dim),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return model


def tune_ann(Xtr, ytr, Xva, yva, outdir: Path) -> Dict:
    trials = []
    for units in [32, 64, 128]:
        for dropout in [0.0, 0.1, 0.2]:
            for lr in [1e-3, 5e-4]:
                model = build_ann(Xtr.shape[1], ytr.shape[1], units, dropout, lr)
                h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, verbose=0, batch_size=64)
                trials.append({
                    "units": units,
                    "dropout": dropout,
                    "lr": lr,
                    "val_loss": min(h.history["val_loss"]),
                })
    tdf = pd.DataFrame(trials).sort_values("val_loss")
    tdf.to_csv(outdir / "ann_tuning_results.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=tdf, x="units", y="val_loss", hue="dropout", style="lr", s=90)
    plt.title("ANN Hyperparameter Tuning")
    plt.tight_layout()
    plt.savefig(outdir / "ann_hyperparameter_tuning.png", dpi=200)
    plt.close()
    return tdf.iloc[0].to_dict()


def build_bnn(input_dim: int, output_dim: int, lr: float = 1e-3) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tfp.layers.DenseFlipout(64, activation="relu"),
        tfp.layers.DenseFlipout(32, activation="relu"),
        tfp.layers.DenseFlipout(output_dim),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return model


def tune_bnn(Xtr, ytr, Xva, yva, outdir: Path) -> Dict:
    trials = []
    for units1 in [32, 64]:
        for units2 in [16, 32]:
            for lr in [1e-3, 5e-4]:
                model = tf.keras.Sequential([
                    tf.keras.layers.Input(shape=(Xtr.shape[1],)),
                    tfp.layers.DenseFlipout(units1, activation="relu"),
                    tfp.layers.DenseFlipout(units2, activation="relu"),
                    tfp.layers.DenseFlipout(ytr.shape[1]),
                ])
                model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
                h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, verbose=0, batch_size=64)
                trials.append({
                    "units1": units1,
                    "units2": units2,
                    "lr": lr,
                    "val_loss": min(h.history["val_loss"]),
                })

    tdf = pd.DataFrame(trials).sort_values("val_loss")
    tdf.to_csv(outdir / "bnn_tuning_results.csv", index=False)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=tdf, x="units1", y="val_loss", hue="units2", style="lr", s=90)
    plt.title("BNN Hyperparameter Tuning")
    plt.tight_layout()
    plt.savefig(outdir / "bnn_hyperparameter_tuning.png", dpi=200)
    plt.close()
    return tdf.iloc[0].to_dict()


def ann_mixed_effect_residuals(df: pd.DataFrame, residuals: np.ndarray, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ev_means = pd.DataFrame({cfg.event_col: df[cfg.event_col], "res": residuals.mean(axis=1)}).groupby(cfg.event_col).mean().reset_index()
    inter = ev_means.rename(columns={"res": "inter_event_residual"})
    intra = pd.DataFrame({
        cfg.event_col: df[cfg.event_col],
        "intra_event_residual": residuals.mean(axis=1) - df[cfg.event_col].map(inter.set_index(cfg.event_col)["inter_event_residual"]),
    })
    return inter, intra


def plot_regression(y_true, y_pred, name: str, outdir: Path):
    r = np.corrcoef(y_true.flatten(), y_pred.flatten())[0, 1]
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.35)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], "r--")
    plt.xlabel("Target")
    plt.ylabel("Predicted")
    plt.title(f"{name} Regression (r={r:.3f})")
    plt.tight_layout()
    plt.savefig(outdir / f"{name.lower()}_regression.png", dpi=200)
    plt.close()


def plot_residuals(inter: pd.DataFrame, intra: pd.DataFrame, prefix: str, outdir: Path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(inter["inter_event_residual"], kde=True, ax=ax[0])
    ax[0].set_title("Inter-event residuals")
    sns.histplot(intra["intra_event_residual"], kde=True, ax=ax[1])
    ax[1].set_title("Intra-event residuals")
    plt.tight_layout()
    plt.savefig(outdir / f"{prefix}_residuals_inter_intra.png", dpi=200)
    plt.close(fig)


def sensitivity_plots(model, scaler: StandardScaler, cfg: Config, base: pd.Series, outdir: Path, prefix: str):
    for var in ["Mw", "Rjb", "Vs30"]:
        vals = np.linspace(base[var] * 0.6, base[var] * 1.4, 80)
        rows = []
        for v in vals:
            x = base.copy()
            x[var] = v
            rows.append(x[cfg.features].values)
        X = scaler.transform(np.array(rows, dtype=float))
        y = model.predict(X, verbose=0)
        plt.figure(figsize=(7, 4))
        for k, p in enumerate(cfg.target_periods):
            plt.plot(vals, y[:, k], label=f"T={p}s")
        plt.xlabel(var)
        plt.ylabel("Predicted ln(SA)")
        plt.title(f"{prefix}: SA Sensitivity vs {var}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{prefix.lower()}_sensitivity_{var.lower()}.png", dpi=200)
        plt.close()


def rjb_two_periods_plot(model, scaler, cfg: Config, base, outdir: Path, prefix: str):
    r = np.linspace(max(1.0, base["Rjb"] * 0.2), base["Rjb"] * 2.0, 120)
    rows = []
    for rv in r:
        x = base.copy()
        x["Rjb"] = rv
        rows.append(x[cfg.features].values)
    X = scaler.transform(np.array(rows, dtype=float))
    y = model.predict(X, verbose=0)
    idx = [0, min(1, len(cfg.target_periods)-1)]
    plt.figure(figsize=(7, 4))
    for i in idx:
        plt.plot(r, y[:, i], label=f"T={cfg.target_periods[i]}s")
    plt.xlabel("Rjb (km)")
    plt.ylabel("Predicted ln(SA)")
    plt.title(f"{prefix}: Predicted SA vs Rjb (2 Periods)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"{prefix.lower()}_rjb_two_periods.png", dpi=200)
    plt.close()


def std_table(inter, intra, cfg: Config, outdir: Path, prefix: str):
    rows = []
    for p in cfg.target_periods:
        s_inter = inter["inter_event_residual"].std(ddof=1)
        s_intra = intra["intra_event_residual"].std(ddof=1)
        rows.append({"period": p, "sigma_inter": s_inter, "sigma_intra": s_intra, "sigma_total": np.sqrt(s_inter**2 + s_intra**2)})
    pd.DataFrame(rows).to_csv(outdir / f"{prefix.lower()}_sigma_table.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to Dataset-04 CSV")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--periods", nargs="+", type=float, default=[0.2, 1.0])
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = Config(target_periods=args.periods, features=["Mw", "Rjb", "Vs30"])
    df = load_dataset(Path(args.data), cfg)
    plot_distributions(df, cfg, outdir)

    X = df[cfg.features].values
    y = df[[f"SA_T{p}" for p in cfg.target_periods]].values

    Xtr, Xte, ytr, yte, dtr, dte = train_test_split(X, y, df, test_size=0.2, random_state=42)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, random_state=42)

    scaler = StandardScaler().fit(Xtr)
    Xtrs, Xvas, Xtes = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    best = tune_ann(Xtrs, ytr, Xvas, yva, outdir)
    ann = build_ann(Xtrs.shape[1], ytr.shape[1], int(best["units"]), float(best["dropout"]), float(best["lr"]))
    ann.fit(Xtrs, ytr, validation_data=(Xvas, yva), epochs=150, verbose=0, batch_size=64)
    yhat_ann = ann.predict(Xtes, verbose=0)

    best_bnn = tune_bnn(Xtrs, ytr, Xvas, yva, outdir)
    bnn = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtrs.shape[1],)),
        tfp.layers.DenseFlipout(int(best_bnn["units1"]), activation="relu"),
        tfp.layers.DenseFlipout(int(best_bnn["units2"]), activation="relu"),
        tfp.layers.DenseFlipout(ytr.shape[1]),
    ])
    bnn.compile(optimizer=tf.keras.optimizers.Adam(float(best_bnn["lr"])), loss="mse")
    bnn.fit(Xtrs, ytr, validation_data=(Xvas, yva), epochs=150, verbose=0, batch_size=64)
    yhat_bnn = bnn.predict(Xtes, verbose=0)

    plot_regression(yte, yhat_ann, "ANN", outdir)
    plot_regression(yte, yhat_bnn, "BNN", outdir)

    inter_a, intra_a = ann_mixed_effect_residuals(dte.reset_index(drop=True), yte - yhat_ann, cfg)
    inter_b, intra_b = ann_mixed_effect_residuals(dte.reset_index(drop=True), yte - yhat_bnn, cfg)
    plot_residuals(inter_a, intra_a, "ann", outdir)
    plot_residuals(inter_b, intra_b, "bnn", outdir)

    base = dte.iloc[0]
    sensitivity_plots(ann, scaler, cfg, base, outdir, "ANN")
    sensitivity_plots(bnn, scaler, cfg, base, outdir, "BNN")
    rjb_two_periods_plot(ann, scaler, cfg, base, outdir, "ANN")
    rjb_two_periods_plot(bnn, scaler, cfg, base, outdir, "BNN")

    std_table(inter_a, intra_a, cfg, outdir, "ANN")
    std_table(inter_b, intra_b, cfg, outdir, "BNN")

    with open(outdir / "metrics.txt", "w") as f:
        f.write(f"ANN R2: {r2_score(yte, yhat_ann):.4f}\n")
        f.write(f"BNN R2: {r2_score(yte, yhat_bnn):.4f}\n")


if __name__ == "__main__":
    main()
