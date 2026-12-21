# Регуляризация линейных моделей. Евграфов Артемий Иванович.

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import Image, display

work = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
data_dir = work / "data"
results = work / "results"
results.mkdir(exist_ok=True)

print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
      f"pandas {pd.__version__}, scikit-learn {sklearn.__version__}")


def save_table(name, frame):
    frame.to_csv(results / f"{name}.csv", encoding="utf-8-sig")
    display(frame.round(6))


def save_plot(name, figure):
    figure.tight_layout()
    filename = results / f"{name}.png"
    figure.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close(figure)
    if "__file__" not in globals():
        display(Image(filename=str(filename)))


def save_summary(values):
    content = json.dumps(values, ensure_ascii=False, indent=2)
    (results / "results.json").write_text(content + "\n", encoding="utf-8")

import warnings

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

threshold = 1e-8


def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"MAE": mean_absolute_error(actual, predicted), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R²": r2_score(actual, predicted)}


def model_for(name, alpha=1., ratio=0.5):
    regression = {
        "МНК": LinearRegression,
        "Ridge": lambda: Ridge(alpha=alpha, solver="svd"),
        "Lasso": lambda: Lasso(alpha=alpha, max_iter=200000, tol=1e-5),
        "ElasticNet": lambda: ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=200000, tol=1e-5),
    }[name]()
    return Pipeline([("scale", StandardScaler()), ("regression", regression)])


def undo_scale(model, x):
    scale, regression = model.named_steps["scale"], model.named_steps["regression"]
    weights = regression.coef_ / scale.scale_
    intercept = regression.intercept_ - scale.mean_ @ weights
    predicted = x.to_numpy() @ weights + intercept
    np.testing.assert_allclose(predicted, model.predict(x), atol=1e-8, rtol=1e-8)
    return weights, intercept


def manual_cv(model, x, y, splits):
    rows = []
    for fit, valid in splits:
        fitted = clone(model).fit(x.iloc[fit], y.iloc[fit])
        rows.append({"n train": len(fit), "n val": len(valid),
                     "train RMSE": metrics(y.iloc[fit], fitted.predict(x.iloc[fit]))["RMSE"],
                     "val RMSE": metrics(y.iloc[valid], fitted.predict(x.iloc[valid]))["RMSE"]})
    return pd.DataFrame(rows)


def grid_search(model, grid, splits, x, y):
    search = GridSearchCV(model, grid, scoring="neg_root_mean_squared_error", cv=splits,
                          return_train_score=True, refit=True, n_jobs=1, error_score="raise")
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(x, y)
    for message in messages:
        warnings.showwarning(message.message, message.category, message.filename, message.lineno)
    count = sum(issubclass(message.category, ConvergenceWarning) for message in messages)
    raw = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(raw["params"].tolist()).rename(columns=lambda key: key.split("__", 1)[-1])
    table["train RMSE"] = -raw["mean_train_score"]
    table["val RMSE"] = -raw["mean_test_score"]
    table["val std"] = raw["std_test_score"]
    table["ранг"] = raw["rank_test_score"]
    print(search.best_params_, f"RMSE: {-search.best_score_:.6f}; предупреждений о сходимости: {count}")
    return search, table, count

# Вводное задание. Штрафы вручную

weights_demo = np.array([[3., 0.], [1.5, 1.5], [0., 0.]])
np.testing.assert_allclose(np.abs(weights_demo).sum(axis=1), [3, 3, 0])
np.testing.assert_allclose((weights_demo**2).sum(axis=1), [9, 4.5, 0])
save_table("00_штрафы", pd.DataFrame({"L1": np.abs(weights_demo).sum(axis=1),
                                     "L2²": (weights_demo**2).sum(axis=1)}))
penalty = np.array([0.001, 0.01, 0.1])
save_table("00_критерий", pd.DataFrame({"λ": penalty, "A": 0.2 + 10*penalty, "B": 0.3 + penalty}))
a = np.array([1.2, -0.4, 0.1])
soft = np.sign(a) * np.maximum(np.abs(a) - 0.3, 0)
save_table("00_ортогональный_пример", pd.DataFrame({"МНК": a, "Ridge": a/2, "Lasso": soft, "ElasticNet": soft/2}))

# 1. Почти одинаковые признаки

rng_toy = np.random.RandomState(0)
x1 = np.linspace(0., 10., 60)
toy = pd.DataFrame({"x1": x1, "x2": x1+rng_toy.normal(0., 0.1, 60), "x3": rng_toy.normal(0., 1., 60)})
target_toy = pd.Series(2*x1 + rng_toy.normal(0., 1., 60))
x_fit_toy, x_val_toy, y_fit_toy, y_val_toy = train_test_split(toy, target_toy, test_size=0.3, random_state=42)
perturbed_toy = y_fit_toy + np.random.RandomState(11).normal(0, 0.05, len(y_fit_toy))
toy_rows = []
for name, alpha in [("МНК", 1.), ("Ridge", 1.), ("Lasso", 0.05)]:
    model = model_for(name, alpha).fit(x_fit_toy, y_fit_toy)
    perturbed = clone(model).fit(x_fit_toy, perturbed_toy)
    before = model.named_steps["regression"].coef_
    after = perturbed.named_steps["regression"].coef_
    raw_weights, raw_b = undo_scale(model, x_val_toy)
    row = {"модель": name, "train RMSE": metrics(y_fit_toy, model.predict(x_fit_toy))["RMSE"],
           "val RMSE": metrics(y_val_toy, model.predict(x_val_toy))["RMSE"],
           "RMSE сдвига прогноза": metrics(model.predict(x_val_toy), perturbed.predict(x_val_toy))["RMSE"],
           "Δw": np.linalg.norm(after-before), "исходный c1+c2": raw_weights[:2].sum(),
           "исходный b": raw_b}
    row.update({f"w{i}": value for i, value in enumerate(before, 1)})
    row.update({f"c{i}": value for i, value in enumerate(raw_weights, 1)})
    toy_rows.append(row)
print("Корреляция x1 и x2 на обучении:", x_fit_toy["x1"].corr(x_fit_toy["x2"]))
save_table("01_почти_зависимые_признаки", pd.DataFrame(toy_rows).set_index("модель"))

# 2. Условные аграрные показатели

rng = np.random.RandomState(0)
n = 300
temp_mean = rng.normal(18., 3., n)
temp_min = temp_mean - rng.normal(5., 0.5, n)
temp_max = temp_mean + rng.normal(7., 0.5, n)
gdd = np.maximum(temp_mean - 5., 0.) * 100.
rain_total = rng.normal(350., 60., n)
rain_veg = rain_total + rng.normal(0., 20., n)
price_world = rng.normal(100., 5., n)
price_local = price_world + rng.normal(0., 3., n)
temp_mean_copy = temp_mean + rng.normal(0., 0.2, n)
gdd_copy = gdd + rng.normal(0., 5., n)
x = pd.DataFrame({"temp_mean": temp_mean, "temp_min": temp_min, "temp_max": temp_max,
                  "gdd": gdd, "rain_total": rain_total, "rain_veg": rain_veg,
                  "price_world": price_world, "price_local": price_local,
                  "temp_mean_copy": temp_mean_copy, "gdd_copy": gdd_copy})
actual_weights = np.array([1.5, 0., 0.8, 0.02, 0.03, 0., 0.2, 0., 0., 0.])
y = pd.Series(10. + x.to_numpy() @ actual_weights + rng.normal(0., 10., n), name="yield_index")
dev_idx, test_idx = train_test_split(np.arange(n), test_size=0.2, random_state=42)
np.testing.assert_array_equal(np.sort(np.r_[dev_idx, test_idx]), np.arange(n))
x_dev, y_dev = x.iloc[dev_idx].copy(), y.iloc[dev_idx].copy()
assert len(x_dev) == 240 and len(test_idx) == 60 and x_dev.notna().all().all()
print(x_dev.dtypes.to_string())
save_table("02_статистика_dev", x_dev.describe())
exact_dependency = np.allclose(x_dev["gdd"], 100*x_dev["temp_mean"]-500)
rank = int(np.linalg.matrix_rank(StandardScaler().fit_transform(x_dev)))
print("Минимум temp_mean:", x_dev["temp_mean"].min(), "точная зависимость:", exact_dependency)
print(f"Ранг после центрирования и масштабирования: {rank} из {x_dev.shape[1]}.")
fig, ax = plt.subplots(figsize=(8, 6))
heatmap = ax.imshow(x_dev.corr(), cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(x_dev.shape[1]), x_dev.columns, rotation=50, ha="right")
ax.set_yticks(range(x_dev.shape[1]), x_dev.columns)
fig.colorbar(heatmap, ax=ax, label="Корреляция Пирсона")
save_plot("02_корреляции", fig)

# 3. Ручная CV и ориентиры

folds = list(KFold(5, shuffle=True, random_state=42).split(x_dev))
assert all(len(a) == 192 and len(b) == 48 and not np.intersect1d(a, b).size for a, b in folds)
np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(x_dev)))
baseline_models = {"Постоянный прогноз": DummyRegressor(strategy="mean"), "МНК": model_for("МНК")}
baseline_cv = {name: manual_cv(model, x_dev, y_dev, folds) for name, model in baseline_models.items()}
ridge_manual = manual_cv(model_for("Ridge"), x_dev, y_dev, folds)
save_table("03_ручной_Ridge", ridge_manual)
for name, table in baseline_cv.items():
    print(name, "CV RMSE", table["val RMSE"].mean(), "std", table["val RMSE"].std(ddof=0))

fold_picture = np.zeros((5, len(x_dev)), dtype=int)
for number, (_, valid) in enumerate(folds):
    fold_picture[number, valid] = 1
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.imshow(fold_picture, aspect="auto", interpolation="nearest", cmap="Blues")
ax.set(xlabel="Позиция в dev", ylabel="Фолд", title="Тёмным показана валидация")
ax.set_yticks(range(5), range(1, 6))
save_plot("03_схема_CV", fig)

# 4–6. Поиск параметров Ridge, Lasso и ElasticNet

ridge_grid = np.logspace(-3, 4, 20)
lasso_grid = np.logspace(-2, 2, 17)
elastic_grid = np.logspace(-2, 2, 9)
ratios = [0.2, 0.5, 0.8]
ridge_check, _, _ = grid_search(model_for("Ridge"), {"regression__alpha": [1.]}, folds, x_dev, y_dev)
np.testing.assert_allclose(-ridge_check.best_score_, ridge_manual["val RMSE"].mean(), atol=1e-10)
print("Ручной Ridge и GridSearchCV при alpha=1 совпали.")
searches, tables, warning_counts = {}, {}, {}
for name, alphas in [("Ridge", ridge_grid), ("Lasso", lasso_grid), ("ElasticNet", elastic_grid)]:
    parameters = {"regression__alpha": alphas}
    if name == "ElasticNet":
        parameters["regression__l1_ratio"] = ratios
    search, table, messages = grid_search(model_for(name), parameters, folds, x_dev, y_dev)
    searches[name], tables[name], warning_counts[name] = search, table, messages
    save_table(f"04_06_сетка_{name}", table)
    print(f"{name}: {len(table)} вариантов × 5 фолдов и 1 refit.")
    if search.best_params_["regression__alpha"] in [alphas[0], alphas[-1]]:
        print("Выбранное alpha лежит на краю сетки.")
    step = search.best_estimator_.named_steps["regression"]
    if name != "Ridge":
        print("n_iter:", step.n_iter_, "dual_gap:", step.dual_gap_)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name in zip(axes, ["Ridge", "Lasso"]):
    table = tables[name]
    ax.semilogx(table["alpha"], table["train RMSE"], "o-", label="train")
    ax.semilogx(table["alpha"], table["val RMSE"], "o-", label="val")
    ax.axhline(baseline_cv["МНК"]["val RMSE"].mean(), linestyle=":", color="gray", label="МНК, val")
    ax.axvline(searches[name].best_params_["regression__alpha"], color="black", linestyle="--")
    ax.set(title=name, xlabel="alpha", ylabel="RMSE")
    ax.legend()
save_plot("04_05_ошибки_от_alpha", fig)

elastic_heatmap = tables["ElasticNet"].pivot(index="alpha", columns="l1_ratio", values="val RMSE")
fig, ax = plt.subplots(figsize=(6, 4))
photo = ax.imshow(elastic_heatmap, aspect="auto", cmap="viridis_r")
ax.set_xticks(range(len(ratios)), elastic_heatmap.columns)
ax.set_yticks(range(len(elastic_heatmap)), [f"{value:.2g}" for value in elastic_heatmap.index])
ax.set(xlabel="l1_ratio", ylabel="alpha", title="ElasticNet. Средняя CV RMSE")
fig.colorbar(photo, ax=ax)
save_plot("06_ElasticNet", fig)

# 7. Коэффициенты, исходное уравнение и чувствительность

fitted = {name: clone(model).fit(x_dev, y_dev) for name, model in baseline_models.items()}
fitted.update({name: search.best_estimator_ for name, search in searches.items()})
weights = pd.DataFrame(index=x_dev.columns)
original_weights = pd.DataFrame({"в генераторе": actual_weights}, index=x_dev.columns)
stability = []
y_changed = y_dev + np.random.RandomState(505).normal(0., 0.1, len(y_dev))
for name, model in fitted.items():
    if name == "Постоянный прогноз":
        continue
    before = model.named_steps["regression"].coef_
    weights[name] = before
    original_weights[name], intercept = undo_scale(model, x_dev)
    print(name, "исходный свободный член:", intercept)
    changed = clone(model).fit(x_dev, y_changed)
    after = changed.named_steps["regression"].coef_
    active_before = set(x_dev.columns[np.abs(before) > threshold])
    active_after = set(x_dev.columns[np.abs(after) > threshold])
    stability.append({"Модель": name, "L1": np.linalg.norm(before, ord=1), "L2": np.linalg.norm(before),
                      "Активных": len(active_before), "Δw": np.linalg.norm(after-before),
                      "RMSE сдвига": metrics(model.predict(x_dev), changed.predict(x_dev))["RMSE"],
                      "Активные": ", ".join(sorted(active_before)),
                      "После возмущения": ", ".join(sorted(active_after))})
stability_table = pd.DataFrame(stability).set_index("Модель")
save_table("07_веса", weights)
save_table("07_исходные_коэффициенты", original_weights)
save_table("07_чувствительность", stability_table)
ax = weights.plot.bar(figsize=(11, 4))
ax.set(ylabel="Масштабированный коэффициент")
save_plot("07_сравнение_весов", ax.figure)

for name, values in [("Ridge", ridge_grid), ("Lasso", lasso_grid)]:
    paths = pd.DataFrame([model_for(name, alpha).fit(x_dev, y_dev).named_steps["regression"].coef_
                          for alpha in values], index=values, columns=x_dev.columns)
    paths.index.name = "alpha"
    save_table(f"07_траектории_{name}", paths)
    ax = paths.plot(logx=True, figsize=(9, 4))
    ax.set(ylabel="Коэффициент", title=name)
    ax.legend(ncol=2, fontsize=8)
    save_plot(f"07_траектории_{name}", ax.figure)
    if name == "Lasso":
        active = paths.abs().gt(threshold).sum(axis=1)
        ax = active.plot(logx=True, marker="o", figsize=(7, 3.6))
        ax.set(xlabel="alpha", ylabel="Активных коэффициентов", title="Разреженность Lasso")
        save_plot("05_разреженность", ax.figure)

# Выбор по кросс-валидации

ranking_rows = []
for name in fitted:
    if name in baseline_cv:
        errors = baseline_cv[name]["val RMSE"]
        row = {"CV RMSE": errors.mean(), "CV std": errors.std(ddof=0), "параметры": "фиксированы"}
    else:
        search = searches[name]
        row = {"CV RMSE": -search.best_score_, "CV std": search.cv_results_["std_test_score"][search.best_index_],
               "параметры": str(search.best_params_)}
    ranking_rows.append({"вариант": name, **row})
comparison = pd.DataFrame(ranking_rows).set_index("вариант").join(stability_table[["L1", "L2", "Активных"]])
save_table("07_выбор_по_CV", comparison)
ordered = comparison.sort_values("CV RMSE", kind="stable")
chosen = ordered.index[0]
gap = ordered.iloc[1]["CV RMSE"] - ordered.iloc[0]["CV RMSE"]
print(f"До теста выбрана модель {chosen}. Средняя CV RMSE {ordered.iloc[0]['CV RMSE']:.6f}, "
      f"следующий вариант {ordered.index[1]}, разница {gap:.6f}.")
print("Предупреждения во время поиска:", warning_counts)

# 8. Итоговый тест

x_test, y_test = x.iloc[test_idx].copy(), y.iloc[test_idx].copy()
predictions = {name: model.predict(x_test) for name, model in fitted.items()}
test_table = pd.DataFrame({name: metrics(y_test, pred) for name, pred in predictions.items()}).T
test_table["выбрана до теста"] = test_table.index == chosen
save_table("08_итоговые_метрики", test_table)
pred = predictions[chosen]
lower, upper = min(pred.min(), y_test.min()), max(pred.max(), y_test.max())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
axes[0].scatter(pred, y_test)
axes[0].plot([lower, upper], [lower, upper], linestyle="--", color="gray")
axes[0].set(xlabel="Прогноз", ylabel="Факт", aspect="equal", xlim=(lower, upper), ylim=(lower, upper))
axes[1].scatter(pred, y_test - pred)
axes[1].axhline(0, color="gray", linestyle="--")
axes[1].set(xlabel="Прогноз", ylabel="Факт − прогноз")
save_plot("08_тест", fig)
print(f"{chosen}: CV RMSE {comparison.loc[chosen, 'CV RMSE']:.4f}, "
      f"тестовая RMSE {test_table.loc[chosen, 'RMSE']:.4f}.")

# Дополнительные задания

small_rng = np.random.RandomState(42)
base = small_rng.normal(size=(60, 5))
noise = small_rng.normal(size=(60, 10))
related = np.column_stack([factor * base[:, j] + small_rng.normal(0., 0.05, 60)
                           for j, factor in [(0, 1), (1, 1), (2, 1), (0, 0.8), (1, 0.8)]])
small_x = pd.DataFrame(np.column_stack([base, noise, related]))
small_y = pd.Series(base @ np.array([2., -1.5, 0., 3., 0.5]) + small_rng.normal(0., 4., 60))
xs_dev, xs_test, ys_dev, ys_test = train_test_split(small_x, small_y, test_size=0.4, random_state=42)
small_folds = list(KFold(5, shuffle=True, random_state=42).split(xs_dev))
small_scores = {"МНК": manual_cv(model_for("МНК"), xs_dev, ys_dev, small_folds)["val RMSE"].mean()}
small_models = {"МНК": model_for("МНК").fit(xs_dev, ys_dev)}
for name, alphas in [("Ridge", ridge_grid), ("Lasso", lasso_grid), ("ElasticNet", elastic_grid)]:
    parameters = {"regression__alpha": alphas}
    if name == "ElasticNet":
        parameters["regression__l1_ratio"] = ratios
    found, _, _ = grid_search(model_for(name), parameters, small_folds, xs_dev, ys_dev)
    small_models[name], small_scores[name] = found.best_estimator_, -found.best_score_
small_choice = min(small_scores, key=small_scores.get)
print("Выбор по CV до теста в малом наборе:", small_choice)
save_table("доп1_мало_данных", pd.DataFrame([{"Модель": name, "CV RMSE": small_scores[name],
           **metrics(ys_test, model.predict(xs_test))} for name, model in small_models.items()]).set_index("Модель"))

poly_rng = np.random.RandomState(606)
px = np.linspace(0., 10., 100)
poly_x = pd.DataFrame({"x": px})
poly_y = pd.Series(2*px + 3 + 2*np.sin(2*px) + poly_rng.normal(0., 1.5, len(px)))
xp_dev, xp_test, yp_dev, yp_test = train_test_split(poly_x, poly_y, test_size=0.2, random_state=42)
poly_folds = list(KFold(5, shuffle=True, random_state=42).split(xp_dev))
poly_ols = Pipeline([("poly", PolynomialFeatures(12, include_bias=False)), *model_for("МНК").steps])
poly_ridge = Pipeline([("poly", PolynomialFeatures(12, include_bias=False)), *model_for("Ridge").steps])
poly_ols_cv = manual_cv(poly_ols, xp_dev, yp_dev, poly_folds)["val RMSE"].mean()
poly_search, poly_table, _ = grid_search(poly_ridge, {"regression__alpha": ridge_grid}, poly_folds, xp_dev, yp_dev)
poly_choice = "Ridge" if -poly_search.best_score_ < poly_ols_cv else "МНК"
print("Выбор по CV до теста:", poly_choice)
poly_fitted = {"МНК": poly_ols.fit(xp_dev, yp_dev), "Ridge": poly_search.best_estimator_}
save_table("доп2_полиномиальный_тест", pd.DataFrame(
    {name: metrics(yp_test, model.predict(xp_test)) for name, model in poly_fitted.items()}).T)
poly_curve = pd.DataFrame({"x": np.linspace(xp_dev["x"].min(), xp_dev["x"].max(), 400)})
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(xp_dev["x"], yp_dev, s=12, label="dev")
for name, model in poly_fitted.items():
    ax.plot(poly_curve["x"], model.predict(poly_curve), label=name)
    print(name, "норма весов:", np.linalg.norm(model.named_steps["regression"].coef_))
ax.set(xlabel="x", ylabel="y")
ax.legend()
save_plot("доп2_полином", fig)

unit_train, unit_val = x_fit_toy.copy(), x_val_toy.copy()
unit_train["x1"] *= 1000
unit_val["x1"] *= 1000
unit_rows = []
for name, model in [("Без стандартизации", Ridge(alpha=1., solver="svd")), ("Со стандартизацией", model_for("Ridge"))]:
    original = clone(model).fit(x_fit_toy, y_fit_toy).predict(x_val_toy)
    changed = clone(model).fit(unit_train, y_fit_toy).predict(unit_val)
    unit_rows.append({"вариант": name, "RMSE исходная": metrics(y_val_toy, original)["RMSE"],
                      "RMSE после смены единиц": metrics(y_val_toy, changed)["RMSE"],
                      "max |сдвиг|": np.max(np.abs(original-changed))})
save_table("доп_единицы_измерения", pd.DataFrame(unit_rows).set_index("вариант"))

save_summary({"выбор": chosen, "ранг признаков": rank, "CV RMSE": float(comparison.loc[chosen, "CV RMSE"]),
              "тест RMSE": float(test_table.loc[chosen, "RMSE"]), "разница с ближайшим": float(gap),
              "точная зависимость gdd": bool(exact_dependency), "предупреждения": warning_counts,
              "CV RMSE МНК": float(comparison.loc["МНК", "CV RMSE"]),
              "найденные параметры": {name: {key: float(value) for key, value in search.best_params_.items()}
                                     for name, search in searches.items()}})
