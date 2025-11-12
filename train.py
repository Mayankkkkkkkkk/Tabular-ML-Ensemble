
import pickle, json, os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.base import clone

def load_data(path="data/housing_tabular_synthetic.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["price"])
    y = df["price"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def build_preprocessor(cat_cols, num_cols):
    pre = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols),
        ("num", StandardScaler(), num_cols)
    ])
    return pre

def objective_lgb(trial, X_train, X_val, y_train, y_val, pre):
    dtrain = lgb.Dataset(pre.fit_transform(X_train), label=y_train)
    dval = lgb.Dataset(pre.transform(X_val), label=y_val, reference=dtrain)
    params = {
        "objective":"regression",
        "metric":"rmse",
        "verbosity": -1,
        "boosting_type":"gbdt",
        "num_leaves": trial.suggest_int("num_leaves", 16, 128),
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 1e-1),
        "feature_fraction": trial.suggest_uniform("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_uniform("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 7)
    }
    gbm = lgb.train(params, dtrain, num_boost_round=100, valid_sets=[dval], early_stopping_rounds=20, verbose_eval=False)
    preds = gbm.predict(pre.transform(X_val))
    return mean_squared_error(y_val, preds, squared=False)

def objective_xgb(trial, X_train, X_val, y_train, y_val, pre):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 1e-1),
        "subsample": trial.suggest_uniform("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_uniform("colsample_bytree", 0.5, 1.0),
        "tree_method":"auto"
    }
    reg = xgb.XGBRegressor(**params, verbosity=0, n_jobs=1, random_state=42)
    reg.fit(pre.fit_transform(X_train), y_train, eval_set=[(pre.transform(X_val), y_val)], early_stopping_rounds=20, verbose=False)
    preds = reg.predict(pre.transform(X_val))
    return mean_squared_error(y_val, preds, squared=False)

def main():
    X_train, X_test, y_train, y_test = load_data()
    cat_cols = ['city','has_pool']
    num_cols = ['age','income','num_rooms','year_built','dist_center_km']
    pre = build_preprocessor(cat_cols, num_cols)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    study_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study_lgb.optimize(lambda t: objective_lgb(t, X_tr, X_val, y_tr, y_val, pre), n_trials=15, show_progress_bar=False)
    print("LGB best params:", study_lgb.best_params)

    best_lgb = lgb.LGBMRegressor(**study_lgb.best_params, n_estimators=500, random_state=42)
    lgb_pipe = Pipeline([("pre", pre), ("lgb", best_lgb)])
    lgb_pipe.fit(X_train, y_train)

    study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study_xgb.optimize(lambda t: objective_xgb(t, X_tr, X_val, y_tr, y_val, pre), n_trials=15, show_progress_bar=False)
    print("XGB best params:", study_xgb.best_params)

    best_xgb = xgb.XGBRegressor(**study_xgb.best_params, n_estimators=500, random_state=42, n_jobs=1)
    xgb_pipe = Pipeline([("pre", pre), ("xgb", best_xgb)])
    xgb_pipe.fit(X_train, y_train)

    from sklearn.pipeline import Pipeline as SKPipe
    from sklearn.ensemble import StackingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.base import clone

    final_estimators = [
        ("lgb", SKPipe([("pre", pre), ("lgb", clone(best_lgb))])),
        ("xgb", SKPipe([("pre", pre), ("xgb", clone(best_xgb))]))
    ]

    stack = StackingRegressor(estimators=final_estimators, final_estimator=RidgeCV(), n_jobs=1, passthrough=False)
    stack.fit(X_train, y_train)

    preds = stack.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print("Stack RMSE:", rmse)

    os.makedirs("models", exist_ok=True)
    with open("models/stacking_model.pkl", "wb") as f:
        pickle.dump(stack, f)

    info = {"stack_rmse": float(rmse)}
    with open("models/model_info.json", "w") as f:
        json.dump(info, f, indent=2)

if __name__ == "__main__":
    main()
