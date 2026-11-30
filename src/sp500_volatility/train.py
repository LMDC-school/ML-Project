from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from sp500_volatility.metrics import compare, evaluate
from sp500_volatility.split import EMBARGO_DAYS, TRAIN_END, VALID_END, time_split
from sp500_volatility.transforms import FEATURE_COLS, TARGET, load_dataset


MODEL_PATH = Path('models') / 'final_model.joblib'
RESULTS_PATH = Path('models') / 'results.json'
RANDOM_STATE = 42

# Classic volatility forecast: a linear mix of past weekly, monthly and quarterly volatility
LINEAR_FEATURES = ['rv_5d', 'rv_20d', 'rv_60d']

# name: (model class, features, fixed hyperparameters, grid of hyperparameters tuned on validation)
CANDIDATES = {
    'linear': (LinearRegression, LINEAR_FEATURES, {}, [{}]),
    'random_forest': (
        RandomForestRegressor,
        FEATURE_COLS,
        {'n_estimators': 40, 'max_samples': 0.1, 'n_jobs': -1, 'random_state': RANDOM_STATE},
        [{'min_samples_leaf': leaf, 'max_features': feat} for leaf in (50, 200) for feat in (0.5, 1.0)],
    ),
    'boosting': (
        HistGradientBoostingRegressor,
        FEATURE_COLS,
        {'max_iter': 300, 'early_stopping': False, 'random_state': RANDOM_STATE},
        [{'learning_rate': lr, 'max_leaf_nodes': leaves} for lr in (0.05, 0.1) for leaves in (31, 63)],
    ),
}


def fit(name: str, params: dict, df: pd.DataFrame):
    """Train candidate `name` with hyperparameters `params` on df."""
    model_class, features, fixed, _ = CANDIDATES[name]
    model = model_class(**fixed, **params)
    model.fit(df[features], df[TARGET])
    return model


def predict(model, df: pd.DataFrame):
    """Predict with the features the model was trained on."""
    return model.predict(df[list(model.feature_names_in_)])


def tune(name: str, df_trn: pd.DataFrame, df_val: pd.DataFrame) -> list[dict]:
    """Train candidate `name` on df_trn for each point of its grid and score it on df_val."""
    runs = []
    for params in CANDIDATES[name][3]:
        model = fit(name, params, df_trn)
        runs.append({'params': params, 'valid': evaluate(df_val[TARGET], predict(model, df_val))})
    return runs


def best_run(runs: list[dict]) -> dict:
    """Run with the lowest validation RMSE."""
    return min(runs, key = lambda run: run['valid']['rmse'])


def select(tuning: dict[str, list[dict]]) -> str:
    """Name of the candidate with the lowest validation RMSE."""
    return min(tuning, key = lambda name: best_run(tuning[name])['valid']['rmse'])


def validation_table(tuning: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per (candidate, hyperparameters), with its validation scores."""
    rows = [
        {'model': name, 'params': str(run['params']), **run['valid']}
        for name, runs in tuning.items() for run in runs
    ]
    return pd.DataFrame(rows).set_index(['model', 'params'])


def run_training(df: pd.DataFrame) -> tuple[object, dict]:
    """Tune the candidates, retrain the best one on train + validation and score it once on test."""
    df_trn, df_val, df_tst = time_split(df)
    tuning = {name: tune(name, df_trn, df_val) for name in CANDIDATES}
    selected = select(tuning)
    params = best_run(tuning[selected])['params']

    model = fit(selected, params, pd.concat([df_trn, df_val]))
    test = compare(df_tst, predict(model, df_tst), TARGET)

    results = {
        'split': {'train_end': TRAIN_END, 'valid_end': VALID_END, 'embargo_days': EMBARGO_DAYS},
        'candidates': {
            name: {
                'features': CANDIDATES[name][1],
                'fixed_params': CANDIDATES[name][2],
                'runs': runs,
                'best': best_run(runs),
            }
            for name, runs in tuning.items()
        },
        'selected': {'name': selected, 'params': params},
        'test': test.to_dict(orient = 'index'),
    }
    return model, results


def save(model, results: dict, model_path: Path = MODEL_PATH, results_path: Path = RESULTS_PATH) -> None:
    """Save the final model and the experiment results."""
    model_path.parent.mkdir(parents = True, exist_ok = True)
    joblib.dump(model, model_path)
    results_path.write_text(json.dumps(results, indent = 2))


def load_model(path: Path = MODEL_PATH):
    """Load the final model."""
    return joblib.load(path)


def load_results(path: Path = RESULTS_PATH) -> dict:
    """Load the experiment results."""
    return json.loads(Path(path).read_text())


def main() -> None:
    """Run the full training and print the validation and test scores."""
    model, results = run_training(load_dataset())
    save(model, results)
    tuning = {name: c['runs'] for name, c in results['candidates'].items()}
    print('Validation (all candidates):')
    print(validation_table(tuning).round(5).to_string())
    print(f"\nSelected: {results['selected']['name']} {results['selected']['params']}")
    print('\nTest (final model, trained on train + validation):')
    print(pd.DataFrame(results['test']).T.round(5).to_string())
    print(f'\nSaved {MODEL_PATH} and {RESULTS_PATH}')


if __name__ == '__main__':
    main()
