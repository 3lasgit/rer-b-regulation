from rerb.forecast import model as fm


def test_model_beats_naive_baseline(featured):
    X_train, X_test, y_train, y_test = fm.split_by_date(featured, test_days=2)
    assert X_test.index.intersection(X_train.index).empty
    model = fm.fit(X_train, y_train, {"n_estimators": 150})
    table = fm.error_table(model, X_train, y_train, X_test, y_test)
    test = table.loc["Test"]
    assert test.loc["LightGBM", "MAE (s)"] < test.loc["Naïf (retard amont)", "MAE (s)"]


def test_save_and_load(tmp_path, featured):
    X_train, _, y_train, _ = fm.split_by_date(featured, test_days=2)
    model = fm.fit(X_train, y_train, {"n_estimators": 20})
    path = tmp_path / "m.joblib"
    fm.save(model, path)
    assert (fm.load(path).predict(X_train.head(5)) == model.predict(X_train.head(5))).all()


def test_hyperopt_returns_params(featured):
    X_train, _, y_train, _ = fm.split_by_date(featured, test_days=2)
    best = fm.tune_hyperopt(X_train.head(2000), y_train.head(2000), max_evals=3)
    assert {"learning_rate", "num_leaves", "min_child_samples"} <= set(best)
