import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from scipy import stats

FEATURES = ["COMP", "I_RD_intang", "I_Train", "I_OrgCap", "I_Soft_DB"]
# TODO: Generalized Additive Models
# TODO: SHAP values

TARGET_VAR_1 = "labor_productivity"  # GO_CP / EMP
TARGET_VAR_2 = "VA_CP"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_VAR_1] = df["GO_CP"] / df["EMP"].replace(0, np.nan)

    cols = FEATURES + [TARGET_VAR_1, TARGET_VAR_2]

    df = (
        df[cols]
        .replace("NA", np.nan)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    df[cols] = df[cols].astype(float)
    return df


def _split(df: pd.DataFrame, target: str):
    X = df[FEATURES]
    y = df[target]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def _make_pipelines() -> dict:
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=100,
                random_state=42
            ))
        ]),
    }


def run_models(
    df: pd.DataFrame,
    target: str,
    best_by: str = "CV R²"
):
    """
    best_by options:
        'CV R²'   -> higher is better
        'R²'      -> higher is better
        'RMSE'    -> lower is better
        'MAE'     -> lower is better
    """

    data = prepare_features(df)

    X_train, X_test, y_train, y_test = _split(data, target)

    results = []
    fitted_models = {}

    for name, pipeline in _make_pipelines().items():

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        cv_r2 = cross_val_score(
            pipeline,
            data[FEATURES],
            data[target],
            cv=5,
            scoring="r2"
        ).mean()

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        results.append({
            "Model": name,
            "R²": round(r2_score(y_test, y_pred), 4),
            "CV R²": round(cv_r2, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
        })

        fitted_models[name] = pipeline

    results_df = pd.DataFrame(results)

    if best_by in ["R²", "CV R²"]:
        best_idx = results_df[best_by].idxmax()
        results_df = results_df.sort_values(best_by, ascending=False)

    elif best_by in ["RMSE", "MAE"]:
        best_idx = results_df[best_by].idxmin()
        results_df = results_df.sort_values(best_by, ascending=True)

    else:
        raise ValueError("best_by must be one of: 'R²', 'CV R²', 'RMSE', 'MAE'")

    best_model_name = results_df.loc[best_idx, "Model"]
    best_model = fitted_models[best_model_name]

    return results_df.reset_index(drop=True), best_model_name, best_model


def feature_importance(
    df: pd.DataFrame,
    target: str,
    best_by: str = "CV R²"
) -> pd.DataFrame:
    """
    Uses best model selected by run_models().
    For Linear Regression returns coefficients.
    For tree models returns feature_importances_.
    """

    data = prepare_features(df)

    print(f"Number features: {len(FEATURES)} for Number of Samples: {data.shape[0]}")

    results_df, best_model_name, best_model = run_models(
        df,
        target,
        best_by=best_by
    )

    print(f"Best model selected by {best_by}: {best_model_name}")
    display(results_df)

    model = best_model.named_steps["model"]

    if best_model_name == "Linear Regression":

        imp = pd.DataFrame({
            "feature": FEATURES,
            "importance": model.coef_,
            "abs_importance": np.abs(model.coef_)
        }).sort_values("abs_importance", ascending=False)

        return imp[["feature", "importance"]]

    else:

        imp = pd.DataFrame({
            "feature": FEATURES,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)

        return imp

def plot_target_relationship(df: pd.DataFrame):
    data = prepare_features(df)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[[TARGET_VAR_1, TARGET_VAR_2]])
    x = pd.Series(scaled[:, 0], name=TARGET_VAR_1)
    y = pd.Series(scaled[:, 1], name=TARGET_VAR_2)

    slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
    line = slope * x + intercept

    corr_pearson, _ = stats.pearsonr(x, y)
    corr_spearman, _ = stats.spearmanr(x, y)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.scatter(x, y, alpha=0.4, edgecolors="k", linewidths=0.3, label="Observations")
    ax.plot(x, line, color="red", linewidth=1.5, label=f"OLS fit (R²={r_value**2:.3f})")
    ax.set_xlabel(f"{TARGET_VAR_1} (normalized)")
    ax.set_ylabel(f"{TARGET_VAR_2} (normalized)")
    ax.set_title(f"{TARGET_VAR_1} vs {TARGET_VAR_2}")
    ax.legend()
    ax.text(
        0.05, 0.95,
        f"Pearson r: {corr_pearson:.3f}\nSpearman ρ: {corr_spearman:.3f}\np-value: {p_value:.3e}",
        transform=ax.transAxes, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7)
    )

    axes[1].hist2d(x, y, bins=30, cmap="YlOrRd")
    axes[1].set_xlabel(f"{TARGET_VAR_1} (normalized)")
    axes[1].set_ylabel(f"{TARGET_VAR_2} (normalized)")
    axes[1].set_title("Density heatmap")
    plt.colorbar(axes[1].collections[0], ax=axes[1], label="Count")

    plt.tight_layout()
    plt.show()

    return pd.DataFrame({
        "Metric": ["Pearson r", "Spearman ρ", "OLS slope", "OLS intercept", "R²", "p-value"],
        "Value": [corr_pearson, corr_spearman, slope, intercept, r_value**2, p_value]
    }).round(4)


# ---------------------------------------------------------------------------
# Assumptions 1 to 6: X and y, best ML model, importance, save
# ---------------------------------------------------------------------------

from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import KFold, cross_val_predict

ID_COLUMNS = ["nace_r2_code", "nace_r2_name", "geo_code", "geo_name", "year"]


def experiment_data(df: pd.DataFrame, features: list, target: str) -> pd.DataFrame:
    """X and y of one assumption, complete rows only."""
    return df[features + [target]].replace([np.inf, -np.inf], np.nan).dropna().astype(float)


MIN_ROWS = 15          # sectors with fewer complete rows are not fitted
ALL = "All countries together"
SHORT = {"Linear Regression": "LR", "Random Forest": "RF", "Gradient Boosting": "GB"}


def fit_sector(data: pd.DataFrame, features: list, target: str) -> list:
    """Fits every ML model on one sector.
    RMSE: on rows the model has not seen (5 folds, each row is tested once). error: RMSE / std of y.
    Importance: LR coefficients or RF/GB feature_importances_, fitted on all rows. Empty if the feature never changes."""
    X, y = data[features].to_numpy(), data[target].to_numpy()
    folds = KFold(5, shuffle=True, random_state=42)
    rows = []
    for name, pipeline in _make_pipelines().items():
        rmse = np.sqrt(mean_squared_error(y, cross_val_predict(pipeline, X, y, cv=folds)))
        model = pipeline.fit(X, y).named_steps["model"]
        importance = model.coef_ if name == "Linear Regression" else model.feature_importances_
        rows.append({"ML model": name, "rows": len(y), "RMSE": rmse, "error": rmse / y.std(),
                     **dict(zip(features, np.where(np.ptp(X, axis=0) == 0, np.nan, importance)))})
    return rows


def run_assumption(df: pd.DataFrame, sectors: dict, features: list, target: str) -> dict:
    """Runs fit_sector() for each country and for all countries together.
    The best ML model of a country is the one with the lowest RMSE in most sectors (ties: best average rank)."""
    names = {**dict(df[["geo_code", "geo_name"]].drop_duplicates().values), ALL: ALL}
    jobs = []
    for country in names:
        part = df if country == ALL else df[df["geo_code"] == country]
        for code in sectors:
            data = experiment_data(part[part["nace_r2_code"] == code], features, target)
            if len(data) >= MIN_ROWS:
                jobs.append((country, code, data))
    fitted = Parallel(n_jobs=-1)(delayed(fit_sector)(data, features, target) for _, _, data in jobs)
    fits = pd.DataFrame([{"country": country, "code": code, **row}
                         for (country, code, _), rows in zip(jobs, fitted) for row in rows])

    fits["rank"] = fits.groupby(["country", "code"])["RMSE"].rank(method="min")
    ranks = fits.assign(win=fits["rank"] == 1).groupby(["country", "ML model"]).agg(wins=("win", "sum"), rank=("rank", "mean"))
    best = ranks.sort_values(["wins", "rank"], ascending=[False, True]).groupby("country").head(1).reset_index()
    best = best.set_index("country")["ML model"]

    table = ranks.unstack("ML model").reindex(names)
    summary = pd.DataFrame({"country": pd.Series(names), "sectors": fits.groupby("country")["code"].nunique()})
    for name, short in SHORT.items():
        summary[f"{short} best in"] = table[("wins", name)].astype(int)
    for name, short in SHORT.items():
        summary[f"{short} average rank"] = table[("rank", name)].round(2)
    summary["used"] = best.map(SHORT)
    return {"fits": fits, "best": best, "summary": summary.loc[list(names)].reset_index(drop=True),
            "names": names, "sectors": sectors, "features": features}


def plot_assumption(results: dict, title: str):
    """Shows how often each ML model is best, then the heatmap of each country and of all countries together."""
    display(results["summary"])
    for country in results["names"]:
        plot_importance(results, country, title)


def plot_importance(results: dict, country: str, title: str):
    """Heatmap of the best ML model of one country, one row per sector: its error, then the importance of each feature."""
    fits, sectors, features, best = results["fits"], results["sectors"], results["features"], results["best"][country]
    table = fits[(fits["country"] == country) & (fits["ML model"] == best)].set_index("code").reindex(list(sectors))
    fitted = table["rows"].notna().to_numpy()
    error, importance = table[["error"]].astype(float), table[features].astype(float)

    errors = LinearSegmentedColormap.from_list("errors", ["#fff6ec", "#f5a55b", "#a8480c"])
    if best == "Linear Regression":
        colours = importance.div(importance.abs().max(axis=1).replace(0, np.nan), axis=0)
        cmap, low = LinearSegmentedColormap.from_list("signed", ["#8f1d1d", "#e34948", "#f0efec", "#2a78d6", "#0d366b"]), -1
        name, scale = "LR coefficients (can be negative)", "relative to the largest in the row"
    else:
        colours = importance
        cmap, low = LinearSegmentedColormap.from_list("importance", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"]), 0
        name, scale = f"{SHORT[best]} importance (each row adds up to 1)", "importance"
    for c in (errors, cmap):
        c.set_bad("#d9d9d9")
    form = lambda v: f"{v:.2f}" if abs(v) >= 0.1 or abs(v) < 1e-12 else f"{v:.1g}"

    fig, axes = plt.subplots(1, 2, figsize=(13, 0.36 * len(table) + 2.6), sharey=True, layout="constrained",
                             width_ratios=[1, len(features)])
    panels = [(error, error, errors, 0, "Error", "RMSE / std of y"), (importance, colours, cmap, low, name, scale)]
    for ax, (numbers, shades, c, vmin, heading, label) in zip(axes, panels):
        image = ax.imshow(shades.to_numpy(), cmap=c, vmin=vmin, vmax=1, aspect="auto")
        ax.set_title(heading, fontsize=11)
        ax.set_xticks(range(numbers.shape[1]), numbers.columns, rotation=-30, ha="left")
        ax.set_yticks(range(len(table)), [f"{k}  {n if len(n) <= 42 else n[:40] + '...'}" for k, n in sectors.items()])
        ax.set_xticks(np.arange(-0.5, numbers.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(numbers.to_numpy()):
            if np.isfinite(value):
                red, green, blue, _ = c(image.norm(shades.iat[i, j]))
                dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.55
                ax.text(j, i, form(value), ha="center", va="center", fontsize=8, color="white" if dark else "#191919")
            else:
                ax.text(j, i, "constant" if fitted[i] else "few rows", ha="center", va="center", fontsize=7, color="#555555")
        fig.colorbar(image, ax=axes, shrink=0.6, label=label, extend="max" if ax is axes[0] else "neither")
    fig.suptitle(f"{title}\n{results['names'][country]}: {best}", fontsize=13)
    plt.show()
    plt.close(fig)


def save_experiment(path, df: pd.DataFrame, sectors: dict, features: list, target: str, source: list):
    """Saves X and y of one assumption to Excel, plus the columns that ratios were calculated from. Nothing is fitted."""
    df = df[df["nace_r2_code"].isin(sectors)]
    data = experiment_data(df, features, target)
    table = pd.concat([df.loc[data.index, ID_COLUMNS],
                       data[features].add_prefix("X: "), data[[target]].add_prefix("y: "),
                       df.loc[data.index, source].add_prefix("source: ")], axis=1)
    save_tables(path, {"X and y": table.sort_values(["nace_r2_code", "geo_code", "year"])})
    print(f"{path}: {len(data)} rows")


def save_tables(path, tables: dict):
    """Saves {sheet name: table} to one Excel file with bold, frozen and filterable headers."""
    from openpyxl.styles import Font, PatternFill

    colours = {"X": "BDD7EE", "y": "F8CBAD"}
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, table in tables.items():
            table.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor=colours.get(str(cell.value).split(":")[0], "D9D9D9"))
                ws.column_dimensions[cell.column_letter].width = max(12, min(30, len(str(cell.value)) + 4))
