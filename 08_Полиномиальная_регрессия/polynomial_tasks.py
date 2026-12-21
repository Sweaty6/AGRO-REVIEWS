# Полиномиальная регрессия. Евграфов Артемий Иванович.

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

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def model_for(degree):
    if degree == 0:
        return DummyRegressor(strategy="mean")
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("regression", LinearRegression()),
    ])


def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"Средний остаток": float(np.mean(np.asarray(actual) - predicted)),
            "MAE": mean_absolute_error(actual, predicted), "MSE": mse,
            "RMSE": np.sqrt(mse), "R²": r2_score(actual, predicted)}


def split_indices(size):
    train, remaining = train_test_split(np.arange(size), test_size=0.4, random_state=42)
    val, test = train_test_split(remaining, test_size=0.5, random_state=42)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, val, test])), np.arange(size))
    return train, val, test


def model_name(degree):
    return "Постоянный прогноз" if degree == 0 else f"Степень {degree}"


def residual_axis(ax, x, actual, model, title):
    ax.scatter(x["x"], actual - model.predict(x), s=17, alpha=0.7)
    ax.axhline(0, color="gray", linestyle="--")
    ax.set(title=title, xlabel="x, усл. ед.", ylabel="Факт − прогноз")

# Вводное задание. Признаки вручную

one = np.array([[-1], [0], [2]])
two = np.array([[2, 3]])
for case, raw_x, degree, expected, names in [
    ("один_признак", one, 3, [[-1, 1, -1], [0, 0, 0], [2, 4, 8]], ["x"]),
    ("два_признака", two, 2, [[2, 3, 4, 6, 9]], ["x1", "x2"]),
]:
    transformer = PolynomialFeatures(degree, include_bias=False)
    converted = transformer.fit_transform(raw_x)
    np.testing.assert_array_equal(converted, expected)
    save_table(f"00_{case}", pd.DataFrame(converted, columns=transformer.get_feature_names_out(names)))

# 1. Изгиб остатков в примере без шума

demo = pd.DataFrame({"x": np.arange(1., 11.)})
demo_target = 10 * demo["x"] + 0.5 * (demo["x"] - 5.5) ** 2
demo_models = {
    1: LinearRegression().fit(demo, demo_target),
    2: Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                 ("regression", LinearRegression())]).fit(demo, demo_target),
}
demo_quadratic = demo_models[2].named_steps["regression"]
np.testing.assert_allclose([demo_quadratic.intercept_, *demo_quadratic.coef_], [15.125, 4.5, 0.5])
print("Прямая:", demo_models[1].intercept_, demo_models[1].coef_)
print("Квадратичная:", demo_quadratic.intercept_, demo_quadratic.coef_)
save_table("01_демонстрация_метрики", pd.DataFrame({
    model_name(d): metrics(demo_target, model.predict(demo)) for d, model in demo_models.items()
}).T)

grid_demo = pd.DataFrame({"x": np.linspace(1., 10., 250)})
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.scatter(demo["x"], demo_target, label="наблюдения")
for degree, model in demo_models.items():
    ax.plot(grid_demo["x"], model.predict(grid_demo), label=model_name(degree))
ax.set(xlabel="x, усл. ед.", ylabel="y, усл. ед.")
ax.legend()
save_plot("01_прямая_и_парабола", fig)

fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 3.5))
for ax, (degree, model) in zip(axes, demo_models.items()):
    residual_axis(ax, demo, demo_target, model, model_name(degree))
save_plot("01_остатки_демонстрации", fig)

# 2. Основные данные и разбиение 60/20/20

rng = np.random.default_rng(101)
x = rng.uniform(-1., 1., 120)
features = pd.DataFrame({"x": x})
target = pd.Series(2. + 1.5 * x - 2.5 * x**2 + rng.normal(0., 0.4, len(x)), name="y")
train_idx, val_idx, test_idx = split_indices(len(features))
assert (len(train_idx), len(val_idx), len(test_idx)) == (72, 24, 24)
x_train, x_val = features.iloc[train_idx], features.iloc[val_idx]
y_train, y_val = target.iloc[train_idx], target.iloc[val_idx]
assert features.notna().all().all() and target.notna().all()
print(features.dtypes.to_string(), target.dtype)
save_table("02_описание_train", x_train.assign(y=y_train).describe())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.scatter(x_train["x"], y_train, s=22, alpha=0.75)
ax.set(xlabel="x, усл. ед.", ylabel="y, усл. ед.", title="Только обучение, 72 наблюдения")
save_plot("02_обучающие_точки", fig)

# 3–4. Постоянный прогноз, прямая и квадратичная модель

models = {degree: model_for(degree).fit(x_train, y_train) for degree in range(3)}
rows = []
for degree, model in models.items():
    for part, x_part, y_part in [("train", x_train, y_train), ("val", x_val, y_val)]:
        rows.append({"Модель": model_name(degree), "Часть": part, **metrics(y_part, model.predict(x_part))})
short_table = pd.DataFrame(rows).set_index(["Модель", "Часть"])
save_table("03_ориентиры_и_квадратичная", short_table)

x_train_min, x_train_max = x_train["x"].min(), x_train["x"].max()
dev_x = pd.concat([x_train, x_val])["x"]
grid = pd.DataFrame({"x": np.linspace(dev_x.min(), dev_x.max(), 400)})
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, degrees in zip(axes, [(0, 1), (1, 2)]):
    ax.scatter(x_train["x"], y_train, s=12, label="train")
    if 2 in degrees:
        ax.scatter(x_val["x"], y_val, s=17, marker="x", label="val")
    for degree in degrees:
        ax.plot(grid["x"], models[degree].predict(grid), label=model_name(degree))
    for bound in [x_train_min, x_train_max]:
        ax.axvline(bound, linestyle=":", color="gray")
    ax.set(xlabel="x, усл. ед.", ylabel="y, усл. ед.")
    ax.legend()
save_plot("03_сравнение_кривых", fig)

fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(12, 3.4))
residual_axis(axes[0], x_train, y_train, models[1], "Прямая, train")
residual_axis(axes[1], x_val, y_val, models[1], "Прямая, val")
residual_axis(axes[2], x_val, y_val, models[2], "Степень 2, val")
save_plot("04_остатки_линейной_и_квадратичной", fig)

# 5. Выбор модели по валидации

for degree in range(3, 16):
    models[degree] = model_for(degree).fit(x_train, y_train)
scores = []
for degree, model in models.items():
    in_train = metrics(y_train, model.predict(x_train))
    in_val = metrics(y_val, model.predict(x_val))
    scores.append({"степень": degree, "вариант": model_name(degree),
                   **{f"train_{key}": in_train[key] for key in ["MAE", "RMSE", "R²"]},
                   **{f"val_{key}": in_val[key] for key in ["MAE", "RMSE", "R²"]}})
score_table = pd.DataFrame(scores).set_index("степень")
save_table("05_перебор_степеней", score_table)
ranking = score_table.sort_values("val_RMSE", kind="stable")
chosen = int(ranking.index[0])
selected = models[chosen]
local_gap = ranking["val_RMSE"].iloc[1] - ranking["val_RMSE"].iloc[0]
print(f"До теста выбрана модель «{model_name(chosen)}»: "
      f"RMSE val = {score_table.loc[chosen, 'val_RMSE']:.4f}. "
      f"Постоянный прогноз: {score_table.loc[0, 'val_RMSE']:.4f}, "
      f"прямая: {score_table.loc[1, 'val_RMSE']:.4f}. "
      f"Разница со вторым местом: {local_gap:.4f}.")
fig, ax = plt.subplots(figsize=(8, 4))
for part, color in zip(["train", "val"], ["#467f8a", "#a3643e"]):
    ax.plot(score_table.index[1:], score_table[f"{part}_RMSE"].iloc[1:], "o-", color=color, label=part)
    ax.axhline(score_table.loc[0, f"{part}_RMSE"], color=color, linestyle=":", label=f"константа, {part}")
ax.set(xlabel="Степень", ylabel="RMSE, усл. ед.")
ax.legend()
save_plot("05_кривая_ошибок", fig)

# 6. Остатки и пять самых больших валидационных ошибок

shown = list(dict.fromkeys([1, 2, chosen, 15]))
fig, axes = plt.subplots(len(shown), 3, sharex="col", sharey="col", figsize=(12, 2.65 * len(shown)))
for degree, (ax_curve, ax_train, ax_val) in zip(shown, axes):
    model = models[degree]
    ax_curve.scatter(x_train["x"], y_train, s=11, label="train")
    ax_curve.scatter(x_val["x"], y_val, s=16, marker="x", label="val")
    ax_curve.plot(grid["x"], model.predict(grid), color="black", linewidth=1)
    ax_curve.set(title=model_name(degree), xlabel="x", ylabel="y")
    residual_axis(ax_train, x_train, y_train, model, "Остатки train")
    residual_axis(ax_val, x_val, y_val, model, "Остатки val")
axes[0, 0].legend()
residual_limit = max(np.abs(np.asarray(y_part) - models[d].predict(x_part)).max()
                     for d in shown for x_part, y_part in [(x_train, y_train), (x_val, y_val)])
axes[0, 1].set_ylim(-1.06 * residual_limit, 1.06 * residual_limit)
axes[0, 2].set_ylim(-1.06 * residual_limit, 1.06 * residual_limit)
save_plot("06_диагностика_степеней", fig)

val_prediction = selected.predict(x_val)
val_errors = x_val.assign(y=y_val, forecast=val_prediction, residual=y_val-val_prediction)
val_errors["abs_residual"] = val_errors["residual"].abs()
val_errors["вне train"] = ~val_errors["x"].between(x_train_min, x_train_max)
save_table("06_пять_ошибок", val_errors.nlargest(5, "abs_residual"))
print(f"Степень 1, train/val: {score_table.loc[1, 'train_RMSE']:.4f} / {score_table.loc[1, 'val_RMSE']:.4f}.")
print(f"Степень 15, train/val: {score_table.loc[15, 'train_RMSE']:.4f} / {score_table.loc[15, 'val_RMSE']:.4f}.")
print("Положительный остаток означает занижение прогноза. Отрицательный означает завышение.")

# 7. Итоговый тест

dev_idx = np.concatenate([train_idx, val_idx])
x_dev, y_dev = features.iloc[dev_idx], target.iloc[dev_idx]
x_test, y_test = features.iloc[test_idx], target.iloc[test_idx]
final_models = {degree: clone(models[degree]).fit(x_dev, y_dev)
                for degree in dict.fromkeys([0, 1, chosen])}
test_predictions = {d: model.predict(x_test) for d, model in final_models.items()}
test_table = pd.DataFrame({model_name(d): metrics(y_test, predictions)
                           for d, predictions in test_predictions.items()}).T
save_table("07_итоговые_метрики", test_table)

prediction = test_predictions[chosen]
lower = min(y_test.min(), prediction.min())
upper = max(y_test.max(), prediction.max())
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].scatter(prediction, y_test)
axes[0].plot([lower, upper], [lower, upper], linestyle="--", color="gray")
axes[0].set(xlabel="Прогноз", ylabel="Факт", xlim=(lower, upper), ylim=(lower, upper), aspect="equal")
residual_axis(axes[1], x_test, y_test, final_models[chosen], "Остатки на тесте")
save_plot("07_тест_факт_и_остатки", fig)
print(f"RMSE выбранной модели: на val {score_table.loc[chosen, 'val_RMSE']:.4f}; "
      f"на тесте {test_table.loc[model_name(chosen), 'RMSE']:.4f}. Тест содержит 24 объекта.")

# 8. Интерполяция и экстраполяция

lo, hi = x_dev["x"].min(), x_dev["x"].max()
points = pd.DataFrame({"x": [-1.5, -0.5, 0., 0.5, 1.5]})
outside = points.assign(положение=np.where(points["x"].between(lo, hi), "внутри", "вне"))
options = list(dict.fromkeys([chosen, 1]))
for d in options:
    outside[model_name(d)] = final_models[d].predict(points)
save_table("08_прогнозы_вне_диапазона", outside)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, limits, label in zip(axes, [(lo, hi), (-1.5, 1.5)], ["Диапазон dev", "Расширенный диапазон"]):
    grid_new = pd.DataFrame({"x": np.linspace(*limits, 400)})
    for d in options:
        ax.plot(grid_new["x"], final_models[d].predict(grid_new), label=model_name(d))
    for bound in [lo, hi]:
        ax.axvline(bound, color="gray", linestyle=":")
    ax.set(xlabel="x, усл. ед.", ylabel="Прогноз y", title=label)
    ax.legend()
save_plot("08_экстраполяция", fig)

# Дополнительное 1. Коэффициенты в исходном базисе

scale = models[2].named_steps["scale"]
regression = models[2].named_steps["regression"]
raw_weights = regression.coef_ / scale.scale_
intercept = regression.intercept_ - scale.mean_ @ raw_weights
restored = intercept + x_val["x"] * raw_weights[0] + x_val["x"]**2 * raw_weights[1]
np.testing.assert_allclose(restored, models[2].predict(x_val), atol=1e-10)
print("Члены 1, x, x²:", intercept, *raw_weights)

# Дополнительное 2. Удобрения и полив

rng_two = np.random.default_rng(202)
fertilizer = rng_two.uniform(20., 100., 300)
water = rng_two.uniform(100., 300., 300)
u, v = (fertilizer - 60.) / 40., (water - 200.) / 100.
x_two = pd.DataFrame({"fertilizer": fertilizer, "water": water})
y_two = pd.Series(4. + 0.8*u + 0.5*v - 0.6*u**2 - 0.4*v**2 + 0.3*u*v
                 + rng_two.normal(0., 0.2, 300))
fit_two, check_two, test_two = split_indices(len(x_two))
two_models = {d: model_for(d).fit(x_two.iloc[fit_two], y_two.iloc[fit_two]) for d in [1, 2, 3]}
two_scores = pd.Series({d: metrics(y_two.iloc[check_two], m.predict(x_two.iloc[check_two]))["RMSE"]
                        for d, m in two_models.items()}, name="RMSE val")
save_table("доп2_валидация", two_scores.to_frame())
print("Признаки степени 2:", two_models[2].named_steps["poly"].get_feature_names_out())
print("fertilizer water — произведение дозы и полива. Суммарная степень равна 2.")
two_choice = int(two_scores.idxmin())
two_dev = np.concatenate([fit_two, check_two])
two_final = model_for(two_choice).fit(x_two.iloc[two_dev], y_two.iloc[two_dev])
save_table("доп2_тест", pd.DataFrame([metrics(y_two.iloc[test_two], two_final.predict(x_two.iloc[test_two]))],
                                    index=[model_name(two_choice)]))
mesh_f, mesh_w = np.meshgrid(np.linspace(20, 100, 34), np.linspace(100, 300, 34))
grid_two = pd.DataFrame({"fertilizer": mesh_f.ravel(), "water": mesh_w.ravel()})
fig = plt.figure(figsize=(11, 4))
for i, d in enumerate([1, 2], 1):
    ax = fig.add_subplot(1, 2, i, projection="3d")
    height = two_models[d].predict(grid_two).reshape(mesh_f.shape)
    ax.plot_surface(mesh_f, mesh_w, height, cmap="viridis")
    ax.set(xlabel="Доза, кг/га", ylabel="Полив, мм", zlabel="Урожайность, т/га", title=model_name(d))
save_plot("доп2_поверхности", fig)

# Дополнительное 3. Неодинаковый разброс

rng_hetero = np.random.default_rng(303)
hetero = rng_hetero.uniform(-1., 1., 120)
x_hetero = pd.DataFrame({"x": hetero})
sigma = 0.15 + 0.6 * (hetero + 1) / 2
y_hetero = pd.Series(2. + 1.5*hetero - 2.5*hetero**2 + rng_hetero.normal(0., sigma))
fit_h, check_h, test_h = split_indices(len(hetero))
dev_h = np.concatenate([fit_h, check_h])
categories = pd.cut(x_hetero.iloc[check_h]["x"], [-1, -1/3, 1/3, np.nextafter(1., 2.)], right=False)
hetero_rows, hetero_test_rows = [], []
fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 3.8))
for ax, degree in zip(axes, [1, 2]):
    mdl = model_for(degree).fit(x_hetero.iloc[fit_h], y_hetero.iloc[fit_h])
    residual_axis(ax, x_hetero.iloc[check_h], y_hetero.iloc[check_h], mdl, model_name(degree))
    errors = y_hetero.iloc[check_h] - mdl.predict(x_hetero.iloc[check_h])
    for interval, group in pd.DataFrame({"интервал": categories, "ошибка": errors}).groupby(
        "интервал", observed=False
    ):
        err = group["ошибка"]
        hetero_rows.append({"Степень": degree, "Интервал": str(interval), "n": len(err),
                            "Среднее": err.mean(), "RMSE": np.sqrt((err**2).mean())})
    final_h = model_for(degree).fit(x_hetero.iloc[dev_h], y_hetero.iloc[dev_h])
    hetero_test_rows.append({"Степень": degree,
                            **metrics(y_hetero.iloc[test_h], final_h.predict(x_hetero.iloc[test_h]))})
save_plot("доп3_неодинаковый_разброс", fig)
save_table("доп3_остатки_по_интервалам", pd.DataFrame(hetero_rows))
save_table("доп3_тест", pd.DataFrame(hetero_test_rows).set_index("Степень"))

save_summary({"выбор": model_name(chosen), "RMSE val": float(score_table.loc[chosen, "val_RMSE"]),
              "RMSE test": float(test_table.loc[model_name(chosen), "RMSE"]),
              "RMSE val прямая": float(score_table.loc[1, "val_RMSE"]),
              "RMSE val степень 15": float(score_table.loc[15, "val_RMSE"]),
              "train/val/test": [72, 24, 24], "разница с ближайшим кандидатом": float(local_gap),
              "степень для двух признаков": two_choice})
