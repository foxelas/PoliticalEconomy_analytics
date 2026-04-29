import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline


FEATURES = ["COMP", "I_RD_intang", "I_Train", "I_OrgCap", "I_Soft_DB"]
TARGET_VAR_1 = "labor_productivity"   # GO_CP / EMP
TARGET_VAR_2 = "VA_CP"

# TODO: Generalized Additive Models
# TODO: SHAP values



def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TARGET_VAR_1] = df["GO_CP"] / df["EMP"].replace(0, np.nan)
    cols = FEATURES + [TARGET_VAR_1, TARGET_VAR_2]
    df = df[cols].replace("NA", np.nan).replace([np.inf, -np.inf], np.nan).dropna()
    df[cols] = df[cols].astype(float)
    return df


def _split(df: pd.DataFrame, target: str):
    X = df[FEATURES]
    y = df[target]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def _make_pipelines() -> dict:
    return {
        "Linear Regression":       Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Random Forest":           Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor(n_estimators=100, random_state=42))]),
        "Gradient Boosting":       Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingRegressor(n_estimators=100, random_state=42))]),
    }


def run_models(df: pd.DataFrame, target: str) -> pd.DataFrame:
    data = prepare_features(df)
    X_train, X_test, y_train, y_test = _split(data, target)
    results = []
    for name, pipeline in _make_pipelines().items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        cv_r2 = cross_val_score(pipeline, data[FEATURES], data[target], cv=5, scoring="r2").mean()
        results.append({
            "Model":    name,
            "R²":       round(r2_score(y_test, y_pred), 4),
            "CV R²":    round(cv_r2, 4),
            "RMSE":     round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        })
    return pd.DataFrame(results).sort_values("CV R²", ascending=False)


def feature_importance(df: pd.DataFrame, target: str) -> pd.DataFrame:
    data = prepare_features(df)
    X, y = data[FEATURES], data[target]
    print(f'Number features: {X.shape[1]} for Number of Samples: {X.shape[0]}')
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    return pd.DataFrame({"feature": FEATURES, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
