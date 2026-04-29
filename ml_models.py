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