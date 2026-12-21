# Метод k ближайших соседей. Евграфов Артемий Иванович.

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

import platform
from time import perf_counter

from sklearn.base import clone
from sklearn.datasets import load_digits, load_iris, make_moons
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV, KFold, ParameterGrid, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def metrics(actual, predicted):
    return {"accuracy": accuracy_score(actual, predicted),
            "balanced accuracy": balanced_accuracy_score(actual, predicted),
            "macro-F1": f1_score(actual, predicted, average="macro", zero_division=0)}


def votes(distances, labels, classes, weights):
    if weights == "uniform":
        weights = np.ones(len(labels))
    elif np.any(distances == 0):
        weights = (distances == 0).astype(float)
    else:
        weights = 1.0 / distances
    counts = np.array([weights[labels == value].sum() for value in classes])
    return weights, counts, counts / counts.sum()


def knn(scaled=True, **parameters):
    return Pipeline([("scale", StandardScaler() if scaled else "passthrough"),
                     ("knn", KNeighborsClassifier(algorithm="brute", **parameters))])


def show_confusion(actual, predicted, labels, names, filename, size=6):
    fig, ax = plt.subplots(figsize=(size, size-0.8))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(xlabel="Прогноз", ylabel="Факт")
    save_plot(filename, fig)
    return matrix

# Вводное задание. Ручной расчёт

manual_points = np.array([[0.2, 0.], [0.6, 0.], [0., 1.], [1.1, 0.2], [1.5, 0.]])
manual_y = np.array([1, 0, 0, 1, 0])
euclid = np.linalg.norm(manual_points, axis=1)
taxi = np.abs(manual_points).sum(axis=1)
np.testing.assert_array_equal(euclid.argsort(), taxi.argsort())
save_table("00_ручные_расстояния", pd.DataFrame({"L2": euclid, "L1": taxi, "класс": manual_y},
                                               index=list("ABCDE")))
for k, answer in zip([1, 3, 5], [1, 0, 0]):
    mdl = KNeighborsClassifier(n_neighbors=k).fit(manual_points, manual_y)
    assert mdl.predict([[0., 0.]])[0] == answer
    print("k =", k, "прогноз =", answer, "вероятности:", mdl.predict_proba([[0., 0.]])[0])
weighted = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(manual_points, manual_y)
single_weights, sums, prop = votes(euclid[:3], manual_y[:3], weighted.classes_, "distance")
np.testing.assert_allclose(prop, weighted.predict_proba([[0., 0.]])[0])
np.testing.assert_allclose(prop, [8/23, 15/23])
print("Веса:", single_weights, "суммы:", sums, "вероятности:", prop)
u, v = np.array([0.8, 0.8]), np.array([1.3, 0.])
assert np.linalg.norm(u) < np.linalg.norm(v) and np.abs(u).sum() > np.abs(v).sum()

# 1. Iris, разбиения и ориентиры

iris = load_iris(as_frame=True)
x, y = iris.data.copy(), iris.target.copy()
names = iris.target_names
dev_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
x_dev, y_dev = x.iloc[dev_idx].copy(), y.iloc[dev_idx].copy()
np.testing.assert_array_equal(np.sort(np.r_[dev_idx, test_idx]), np.arange(len(y)))
assert len(x_dev) == 120 and len(test_idx) == 30
assert x_dev.notna().all().all()
folds = list(StratifiedKFold(5, shuffle=True, random_state=43).split(x_dev, y_dev))
for fit, valid in folds:
    assert (len(fit), len(valid)) == (96, 24)
    assert np.intersect1d(fit, valid).size == 0
    assert set(y_dev.iloc[fit]) == set(y_dev.iloc[valid]) == {0, 1, 2}
np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(120))
save_table("01_состав_dev", x_dev.describe())
display(y_dev.map(dict(enumerate(names))).value_counts())
save_table("01_индексы_dev_test", pd.DataFrame({
    "исходный индекс": np.r_[dev_idx, test_idx], "часть": ["dev"] * len(dev_idx) + ["test"] * len(test_idx)}))
fold_index = pd.concat([pd.DataFrame({"фолд": i, "исходный индекс": x_dev.iloc[valid].index})
                        for i, (_, valid) in enumerate(folds, 1)])
save_table("01_проверочные_строки_фолдов", fold_index)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, a, b, label in [(axes[0], 2, 3, "Лепесток"), (axes[1], 0, 1, "Чашелистик")]:
    for label_id, species in enumerate(names):
        section = x_dev[y_dev == label_id]
        ax.scatter(section.iloc[:, a], section.iloc[:, b], label=species, s=22, alpha=0.8)
    ax.set(xlabel="Длина, см", ylabel="Ширина, см", title=label)
    ax.legend()
save_plot("01_диаграммы_Iris", fig)

base = {"Постоянный": DummyClassifier(strategy="most_frequent"),
        "Логистический": Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=1., max_iter=3000))]),
        "KNN k=5": knn(n_neighbors=5)}
scoring = {"macro_F1": "f1_macro", "accuracy": "accuracy"}
base_results = []
for label, mdl in base.items():
    score = cross_validate(mdl, x_dev, y_dev, cv=folds, scoring=scoring, error_score="raise")
    base_results.append({"модель": label, "macro-F1": score["test_macro_F1"].mean(),
                         "std F1": score["test_macro_F1"].std(ddof=0),
                         "accuracy": score["test_accuracy"].mean()})
baseline_table = pd.DataFrame(base_results).set_index("модель")
save_table("01_ориентиры", baseline_table)

# 2. Смена единиц

converted = x_dev.copy()
converted.iloc[:, 0] *= 1000
unit_rows, unit_deviations = [], []
for title, dataset in [("исходный", x_dev), ("первый столбец ×1000", converted)]:
    for scaled in [False, True]:
        score = cross_validate(knn(scaled=scaled, n_neighbors=5, p=2, weights="uniform"),
                               dataset, y_dev, cv=folds, scoring=scoring, error_score="raise")
        unit_rows.append({"данные": title, "масштабирование": scaled, "macro-F1": score["test_macro_F1"].mean()})
for number, (fit, valid) in enumerate(folds, 1):
    left = StandardScaler().fit(x_dev.iloc[fit]).transform(x_dev.iloc[valid])
    right = StandardScaler().fit(converted.iloc[fit]).transform(converted.iloc[valid])
    np.testing.assert_allclose(left, right, atol=1e-12)
    unit_deviations.append({"фолд": number, "max расхождение": np.max(np.abs(left-right))})
units_table = pd.DataFrame(unit_rows)
save_table("02_смена_единиц", units_table)
save_table("02_проверка_стандартизации", pd.DataFrame(unit_deviations))

# 3. Подбор k, расстояния и весов

parameters = {"knn__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
              "knn__p": [1, 2], "knn__weights": ["uniform", "distance"]}
assert max(parameters["knn__n_neighbors"]) <= min(len(fit) for fit, _ in folds)
candidate_count = len(ParameterGrid(parameters))
print(candidate_count, "вариантов;", candidate_count*len(folds), "обучений CV и 1 refit.")
print("Первые кандидаты в порядке перебора:", list(ParameterGrid(parameters))[:4])
search = GridSearchCV(knn(), parameters, scoring=scoring, refit="macro_F1", cv=folds,
                      return_train_score=True, n_jobs=1, error_score="raise")
search.fit(x_dev, y_dev)
best = search.best_estimator_
grid = pd.DataFrame(search.cv_results_)
grid_table = pd.DataFrame(grid["params"].tolist())
grid_table["train F1"] = grid["mean_train_macro_F1"]
grid_table["CV F1"] = grid["mean_test_macro_F1"]
grid_table["std F1"] = grid["std_test_macro_F1"]
grid_table["rank"] = grid["rank_test_macro_F1"]
save_table("03_сетка_Iris", grid_table)
print("Выбрано до теста:", search.best_params_, "CV macro-F1:", search.best_score_)
k_best = int(search.best_params_["knn__n_neighbors"])
print("Выбранное k на краю сетки:", k_best in (1, 31))
fig, ax = plt.subplots(figsize=(8, 4))
for (p, weight), group in grid_table.groupby(["knn__p", "knn__weights"]):
    ax.plot(group["knn__n_neighbors"], group["CV F1"], "o-", label=f"val, p={p}, {weight}")
    if (p, weight) == (2, "uniform"):
        ax.plot(group["knn__n_neighbors"], group["train F1"], linestyle="--", label="train, p=2, uniform")
ax.set(xlabel="k", ylabel="Macro-F1")
ax.legend(fontsize=8, ncol=2)
save_plot("03_выбор_k", fig)

# 4. Как соседи дали конкретный прогноз

def neighbor_details(model, reference, labels, query, filename):
    transformed = model.named_steps["scale"].transform(query)
    reg = model.named_steps["knn"]
    distances, positions = reg.kneighbors(transformed)
    neighbors = reference.iloc[positions[0]].copy()
    neighbor_labels = labels.iloc[positions[0]].to_numpy()
    weights, total, probabilities = votes(distances[0], neighbor_labels, reg.classes_, reg.weights)
    neighbors["расстояние"] = distances[0]
    neighbors["вид"] = names[neighbor_labels]
    neighbors["голос"] = weights
    np.testing.assert_allclose(probabilities, model.predict_proba(query)[0])
    assert reg.classes_[np.argmax(total)] == model.predict(query)[0]
    save_table(filename, neighbors)
    print("Классы и вероятности:", dict(zip(names[reg.classes_], probabilities)))
    return neighbors


fit, valid = folds[0]
local = clone(best).fit(x_dev.iloc[fit], y_dev.iloc[fit])
query = x_dev.iloc[[valid[0]]]
neighbors = neighbor_details(local, x_dev.iloc[fit], y_dev.iloc[fit], query, "04_соседи_запроса")
print("Проверочный объект:", query.index[0], "факт:", names[y_dev.iloc[valid[0]]],
      "прогноз:", names[local.predict(query)[0]])
fig, ax = plt.subplots(figsize=(7, 4))
for species, subset in neighbors.groupby("вид"):
    ax.scatter(subset.iloc[:, 2], subset.iloc[:, 3], label=species)
ax.scatter(query.iloc[:, 2], query.iloc[:, 3], marker="*", s=130, label="запрос")
ax.set(xlabel="Длина лепестка, см", ylabel="Ширина лепестка, см", title="Проекция соседей на лепестки")
ax.legend()
save_plot("04_соседи", fig)

# 5. Нелинейная граница

moon_x, moon_y = make_moons(n_samples=200, noise=0.25, random_state=7)
moon_fit, moon_val, ym_fit, ym_val = train_test_split(moon_x, moon_y, test_size=0.3,
                                                     stratify=moon_y, random_state=8)
xx, yy = np.meshgrid(np.linspace(moon_x[:, 0].min()-0.15, moon_x[:, 0].max()+0.15, 250),
                     np.linspace(moon_x[:, 1].min()-0.15, moon_x[:, 1].max()+0.15, 230))
plane = np.column_stack([xx.ravel(), yy.ravel()])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True, sharey=True)
moon_rows = []
for ax, k in zip(axes, [1, 7, 31]):
    model = knn(n_neighbors=k, p=2, weights="uniform").fit(moon_fit, ym_fit)
    ax.contourf(xx, yy, model.predict(plane).reshape(xx.shape), levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.3)
    ax.scatter(moon_fit[:, 0], moon_fit[:, 1], c=ym_fit, cmap="coolwarm", s=13, label="train")
    ax.scatter(moon_val[:, 0], moon_val[:, 1], c=ym_val, cmap="coolwarm", marker="x", s=22, label="val")
    ax.set(xlabel="x1", ylabel="x2", title=f"k = {k}")
    moon_rows.append({"k": k, "train accuracy": model.score(moon_fit, ym_fit),
                      "val accuracy": model.score(moon_val, ym_val)})
axes[0].legend()
save_plot("05_нелинейные_границы", fig)
save_table("05_качество_moons", pd.DataFrame(moon_rows).set_index("k"))

# 6. Итоговый тест Iris

print("Замороженное решение Iris:", search.best_params_, "критерий macro-F1,", search.best_score_)
x_test, y_test = x.iloc[test_idx].copy(), y.iloc[test_idx].copy()
final_models = {"Постоянный": clone(base["Постоянный"]).fit(x_dev, y_dev),
                "Логистический": clone(base["Логистический"]).fit(x_dev, y_dev), "KNN": best}
test_pred = best.predict(x_test)
test_table = pd.DataFrame({name: metrics(y_test, model.predict(x_test))
                           for name, model in final_models.items()}).T
save_table("06_итоговые_метрики", test_table)
show_confusion(y_test, test_pred, [0, 1, 2], names, "06_матрица_Iris")
save_table("06_отчёт_по_видам", pd.DataFrame(classification_report(
    y_test, test_pred, target_names=names, output_dict=True, zero_division=0)).T)
wrong = np.flatnonzero(test_pred != y_test.to_numpy())
example = int(wrong[0]) if len(wrong) else int(best.predict_proba(x_test).max(axis=1).argmin())
print("Разбираемый тестовый объект:", x_test.index[example],
      "факт:", names[y_test.iloc[example]], "прогноз:", names[test_pred[example]])
neighbor_details(best, x_dev, y_dev, x_test.iloc[[example]], "06_соседи_тестового_объекта")
print(f"Macro-F1 CV {search.best_score_:.4f}, тест {test_table.loc['KNN', 'macro-F1']:.4f}. "
      f"Ошибок {len(wrong)} из {len(y_test)}.")

# Дополнительное 1. Шумовые признаки

noisy = pd.DataFrame(np.random.RandomState(100).normal(size=(len(x), 20)),
                     columns=[f"noise_{j+1}" for j in range(20)])
x_extra = x.join(noisy).iloc[dev_idx]
noise_search = clone(search).fit(x_extra, y_dev)
noise_cv = float(noise_search.best_score_)
dist_rows = []
for label, extra_x, fitted in [("Iris", x_dev, best), ("Iris + 20 шумов", x_extra, noise_search.best_estimator_)]:
    local = clone(fitted).fit(extra_x.iloc[fit], y_dev.iloc[fit])
    query = local.named_steps["scale"].transform(extra_x.iloc[valid])
    dist, _ = local.named_steps["knn"].kneighbors(query, n_neighbors=5)
    dist_rows.append({"Вариант": label, "k": fitted.named_steps["knn"].n_neighbors,
                      "среднее расстояние до ближнего": dist[:, 0].mean(),
                      "среднее расстояние до 5-го": dist[:, -1].mean(),
                      "CV F1": search.best_score_ if label == "Iris" else noise_cv})
save_table("доп1_шум", pd.DataFrame(dist_rows).set_index("Вариант"))

# Дополнительное 2. KNN-регрессия

reg_rng = np.random.RandomState(101)
x_reg = np.sort(reg_rng.uniform(0, 6, 120)).reshape(-1, 1)
y_reg = np.sin(x_reg[:, 0]) + reg_rng.normal(0, 0.2, 120)
xr_fit, xr_test, yr_fit, yr_test = train_test_split(x_reg, y_reg, test_size=0.2, random_state=42)
reg_pipeline = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor())])
reg_search = GridSearchCV(reg_pipeline, {"knn__n_neighbors": [1, 3, 5, 7, 11, 15, 25]},
                          scoring="neg_root_mean_squared_error",
                          cv=KFold(5, shuffle=True, random_state=42), error_score="raise")
reg_search.fit(xr_fit, yr_fit)
print("Выбор до теста:", reg_search.best_params_)
reg_pred = reg_search.predict(xr_test)
save_table("доп2_регрессия_тест", pd.DataFrame([{
    "k": reg_search.best_params_["knn__n_neighbors"], "RMSE CV": -reg_search.best_score_,
    "MAE test": mean_absolute_error(yr_test, reg_pred),
    "RMSE test": np.sqrt(mean_squared_error(yr_test, reg_pred))}]))

reg_grid = np.linspace(-1, 7, 400).reshape(-1, 1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(xr_fit[:, 0], yr_fit, s=14, label="train")
for k in [1, 7, 25]:
    model = clone(reg_pipeline).set_params(knn__n_neighbors=k).fit(xr_fit, yr_fit)
    ax.plot(reg_grid[:, 0], model.predict(reg_grid), label=f"k={k}")
ax.plot(reg_grid[:, 0], np.sin(reg_grid[:, 0]), linestyle=":", color="black", label="sin(x)")
ax.set(xlabel="x", ylabel="y")
ax.legend()
save_plot("доп2_регрессия", fig)
outer = np.array([[-1.], [7.]])
print("Прогнозы вне диапазона:", reg_search.predict(outer))

# Дополнительное 3. Полный перебор и деревья

def measure(data, queries, algorithm, leaf=30):
    building, finding = [], []
    with threadpool_limits(limits=1):
        for _ in range(3):
            index = NearestNeighbors(n_neighbors=5, algorithm=algorithm, metric="euclidean",
                                     leaf_size=leaf, n_jobs=1)
            started = perf_counter()
            index.fit(data)
            building.append(perf_counter()-started)
            index.kneighbors(queries[:5])
            started = perf_counter()
            distances, positions = index.kneighbors(queries)
            finding.append(perf_counter()-started)
    return np.median(building), np.median(finding), distances, positions


index_rng = np.random.RandomState(303)
index_data, query_data = index_rng.normal(size=(5000, 50)), index_rng.normal(size=(200, 50))
timings = []
algorithms = ["brute", "kd_tree", "ball_tree"]
timing_cases = [(n, d, method, 30) for n in [1000, 5000] for d in [2, 10, 50] for method in algorithms]
timing_cases += [(5000, 10, method, leaf) for method in algorithms[1:] for leaf in [10, 60, 120]]
references = {}
for n, d, method, leaf in timing_cases:
    fit_time, query_time, distances, positions = measure(index_data[:n, :d], query_data[:, :d], method, leaf)
    if method == "brute":
        references[(n, d)] = (distances, positions)
    else:
        ref_dist, ref_pos = references[(n, d)]
        np.testing.assert_allclose(distances, ref_dist, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(np.sort(positions, axis=1), np.sort(ref_pos, axis=1))
    timings.append({"n": n, "d": d, "метод": method, "leaf": leaf, "fit мс": fit_time*1000,
                    "200 запросов мс": query_time*1000, "один запрос мс": query_time*5,
                    "fit + пакет мс": (fit_time+query_time)*1000})
timing = pd.DataFrame(timings)
save_table("доп3_время_поиска", timing)
proc = Path("/proc/cpuinfo")
cpu = platform.processor() or platform.machine()
if proc.exists():
    cpu = next((line.split(":", 1)[1].strip() for line in proc.read_text().splitlines()
                if line.startswith("model name")), cpu)
print("Процессор:", cpu, "потоков: 1, повторов: 3, запросов: 200.")
fixed = timing[timing["leaf"] == 30]
save_table("доп3_самые_быстрые", fixed.loc[fixed.groupby(["n", "d"])["fit + пакет мс"].idxmin()])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for n, ax in zip([1000, 5000], axes):
    for method, group in fixed[fixed["n"] == n].groupby("метод"):
        ax.plot(group["d"], group["200 запросов мс"], "o-", label=method)
    ax.set(xlabel="Число признаков", ylabel="Медиана времени, мс", title=f"{n} объектов")
    ax.legend(fontsize=8)
save_plot("доп3_время_и_размерность", fig)
for method in algorithms:
    equivalent = clone(best).set_params(knn__algorithm=method).fit(x_dev, y_dev)
    np.testing.assert_array_equal(equivalent.predict(x_test), test_pred)

# Дополнительное 4. Изображения digits

digits = load_digits()
digits_x, digits_y = digits.data.astype(float)/16.0, digits.target
print("Размеры images и data:", digits.images.shape, digits_x.shape)
fig, axes = plt.subplots(2, 5, figsize=(9, 3.8))
for number, ax in enumerate(axes.flat):
    ax.imshow(digits.images[np.flatnonzero(digits_y == number)[0]], cmap="gray", vmin=0, vmax=16)
    ax.set_title(str(number))
    ax.axis("off")
save_plot("доп4_пример_цифр", fig)
dig_dev, dig_test = train_test_split(np.arange(len(digits_y)), test_size=0.2, random_state=42, stratify=digits_y)
dig_folds = list(StratifiedKFold(5, shuffle=True, random_state=43).split(digits_x[dig_dev], digits_y[dig_dev]))
dig_search = GridSearchCV(knn(scaled=False, p=2), {"knn__n_neighbors": [1, 3, 5, 7, 11],
                          "knn__weights": ["uniform", "distance"]}, scoring="f1_macro",
                          cv=dig_folds, n_jobs=1, error_score="raise")
dig_search.fit(digits_x[dig_dev], digits_y[dig_dev])
dig_scores = {}
for name, mdl in [("Постоянный", DummyClassifier(strategy="most_frequent")),
                  ("Логистический", LogisticRegression(max_iter=3000))]:
    dig_scores[name] = cross_validate(mdl, digits_x[dig_dev], digits_y[dig_dev], cv=dig_folds,
                                      scoring="f1_macro", error_score="raise")["test_score"].mean()
dig_scores["KNN"] = dig_search.best_score_
save_table("доп4_CV", pd.Series(dig_scores, name="macro-F1").to_frame())
print("До теста выбрано:", dig_search.best_params_)
dig_pred = dig_search.predict(digits_x[dig_test])
dig_result = metrics(digits_y[dig_test], dig_pred)
save_table("доп4_итог", pd.DataFrame([dig_result]))
show_confusion(digits_y[dig_test], dig_pred, list(range(10)), list(range(10)), "доп4_матрица", size=7.5)
digit_errors = np.flatnonzero(dig_pred != digits_y[dig_test])
if len(digit_errors):
    fig, axes = plt.subplots(2, 4, figsize=(10, 4))
    for ax, position in zip(axes.flat, digit_errors[:8]):
        index = dig_test[position]
        ax.imshow(digits.images[index], cmap="gray", vmin=0, vmax=16)
        ax.set_title(f"{digits_y[index]} / {dig_pred[position]}")
    for ax in axes.flat:
        ax.axis("off")
    save_plot("доп4_ошибки_цифр", fig)
    bad = dig_test[digit_errors[0]]
    digit_model = dig_search.best_estimator_.named_steps["knn"]
    distances, local_pos = digit_model.kneighbors(digits_x[[bad]])
    indices = dig_dev[local_pos[0]]
    fig, axes = plt.subplots(1, len(indices)+1, figsize=(max(8, len(indices)*1.3), 2.5), squeeze=False)
    for ax, index, subtitle in zip(axes[0], [bad, *indices], ["запрос"] + [f"d={d:.2f}" for d in distances[0]]):
        ax.imshow(digits.images[index], cmap="gray", vmin=0, vmax=16)
        ax.set_title(f"{digits_y[index]}\n{subtitle}", fontsize=9)
        ax.axis("off")
    save_plot("доп4_соседи_цифры", fig)
    print("Пары ошибок (факт / прогноз):",
          pd.crosstab(digits_y[dig_test][digit_errors], dig_pred[digit_errors]).to_string())

# Дополнительное 5. Тональность текста

demo_text = ["товар отличный качество хорошее", "покупка понравилась качество отличное",
             "доставка быстрая товар понравился", "удобный товар рекомендую покупку",
             "товар плохой качество ужасное", "покупка не понравилась качество плохое",
             "доставка медленная товар сломан", "не рекомендую товар сломался"]
demo_y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
text_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), norm="l2")),
    ("knn", KNeighborsClassifier(n_neighbors=3, metric="cosine", algorithm="brute", weights="uniform")),
])
text_model.fit(demo_text, demo_y)
demo_queries = ["качество хорошее товар понравился", "товар не понравился качество плохое"]
demo_matrix = text_model.named_steps["tfidf"].transform(demo_queries)
assert np.all(demo_matrix.getnnz(axis=1) > 0)
text_distances, text_positions = text_model.named_steps["knn"].kneighbors(demo_matrix)
for i, query in enumerate(demo_queries):
    positions = text_positions[i]
    _, counts, probabilities = votes(text_distances[i], demo_y[positions], np.array([0, 1]), "uniform")
    np.testing.assert_allclose(probabilities, text_model.predict_proba([query])[0])
    print(query, "голоса", counts.tolist())
    save_table(f"доп5_ручные_соседи_{i+1}", pd.DataFrame(
        {"текст": np.array(demo_text)[positions], "метка": demo_y[positions], "расстояние": text_distances[i]}))

reviews = pd.read_csv(data_dir / "amazon_reviews.tsv", sep="\t", header=None, names=["text", "label"], quoting=3)
reviews["key"] = reviews["text"].str.strip().str.casefold()
conflicts = reviews.groupby("key")["label"].transform("nunique").gt(1)
clean = reviews.loc[~conflicts].drop_duplicates("key").copy()
print("Исходных отзывов:", len(reviews), "строк со спорными метками:", int(conflicts.sum()),
      "после удаления повторов:", len(clean))
text_fit, text_test = train_test_split(clean, test_size=0.2, stratify=clean["label"], random_state=42)
assert not set(text_fit["key"]).intersection(text_test["key"])
text_folds = list(StratifiedKFold(5, shuffle=True, random_state=43).split(text_fit, text_fit["label"]))
text_search = GridSearchCV(text_model, {"knn__n_neighbors": [1, 3, 5, 9, 15],
                                       "knn__weights": ["uniform", "distance"]},
                           scoring="f1_macro", cv=text_folds, n_jobs=1, error_score="raise")
text_search.fit(text_fit["text"], text_fit["label"])
text_baselines = {
    "Постоянный": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("model", DummyClassifier(strategy="most_frequent"))]),
    "Логистический": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("model", LogisticRegression(max_iter=2000))]),
    "KNN": text_search.best_estimator_,
}
text_cv = {"KNN": text_search.best_score_}
for key in ["Постоянный", "Логистический"]:
    text_cv[key] = cross_validate(text_baselines[key], text_fit["text"], text_fit["label"], cv=text_folds,
                                  scoring="f1_macro", error_score="raise")["test_score"].mean()
    text_baselines[key].fit(text_fit["text"], text_fit["label"])
print("Параметры TF-IDF KNN до теста:", text_search.best_params_)
text_final = {}
for name, mdl in text_baselines.items():
    preds = mdl.predict(text_test["text"])
    text_final[name] = {"CV macro-F1": text_cv[name], **metrics(text_test["label"], preds)}
    details = classification_report(text_test["label"], preds, output_dict=True, zero_division=0)
    save_table(f"доп5_по_классам_{name}", pd.DataFrame(details).T)
save_table("доп5_отзывы_итог", pd.DataFrame(text_final).T)
text_best = text_baselines["KNN"]
text_predicted = text_best.predict(text_test["text"])
test_vectors = text_best.named_steps["tfidf"].transform(text_test["text"])
print("Нулевых векторов на тесте:", int(np.sum(test_vectors.getnnz(axis=1) == 0)))
for j, pos in enumerate(np.flatnonzero(text_predicted != text_test["label"].to_numpy())[:2], 1):
    d, indices = text_best.named_steps["knn"].kneighbors(test_vectors[pos:pos+1])
    print("Ошибка:", text_test.iloc[pos]["text"], "факт", text_test.iloc[pos]["label"], "прогноз", text_predicted[pos])
    save_table(f"доп5_соседи_ошибки_{j}", text_fit.iloc[indices[0]][["text", "label"]].assign(расстояние=d[0]))

save_summary({"Iris CV macro-F1": float(search.best_score_), "Iris test macro-F1": float(test_table.loc["KNN", "macro-F1"]),
              "Iris test accuracy": float(test_table.loc["KNN", "accuracy"]), "ошибок Iris": len(wrong),
              "k": k_best, "p": int(search.best_params_["knn__p"]), "веса": search.best_params_["knn__weights"],
              "CV F1 с шумом": noise_cv, "digits test macro-F1": float(dig_result["macro-F1"]),
              "Amazon test macro-F1": float(text_final["KNN"]["macro-F1"])})
