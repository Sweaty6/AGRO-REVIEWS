# Логистическая регрессия и метрики. Евграфов Артемий Иванович.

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

from scipy.special import expit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, make_classification
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def probability_one(model, features):
    positive = np.flatnonzero(model.classes_ == 1).item()
    return model.predict_proba(features)[:, positive]


def evaluate(actual, probability, threshold=0.5):
    predicted = (np.asarray(probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "F1": f1_score(actual, predicted, zero_division=0),
            "log_loss": log_loss(actual, probability, labels=[0, 1]),
            "cost": (5*fn + fp) / len(actual)}


def threshold_grid(actual, probability):
    thresholds = np.linspace(0.05, 0.95, 19)
    return pd.DataFrame([{"порог": t, **evaluate(actual, probability, t)} for t in thresholds])


def binary_plot(actual, probability, threshold, labels, name):
    fig, ax = plt.subplots(figsize=(4.8, 4))
    matrix = confusion_matrix(actual, np.asarray(probability) >= threshold, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(title=f"Порог {threshold:.2f}", xlabel="Прогноз", ylabel="Факт")
    save_plot(name, fig)


def ranking_plots(actual, probability, name, positive, points=()):
    precision, recall, pr_cut = precision_recall_curve(actual, probability)
    assert len(precision) == len(recall) == len(pr_cut) + 1
    fpr, tpr, _ = roc_curve(actual, probability)
    area = roc_auc_score(actual, probability)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(recall, precision, label="PR")
    axes[0].axhline(np.mean(actual), color="gray", linestyle="--", label="Доля класса 1")
    axes[1].plot(fpr, tpr, label=f"AUC = {area:.3f}")
    axes[1].fill_between(fpr, tpr, alpha=0.18)
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    for point in points:
        row = evaluate(actual, probability, point)
        axes[0].scatter(row["recall"], row["precision"], label=f"порог {point:.2f}")
        axes[1].scatter(row["FP"] / (row["FP"] + row["TN"]), row["recall"])
    axes[0].set(xlabel="Recall", ylabel="Precision", title=f"PR. Класс 1: {positive}")
    axes[1].set(xlabel="FPR", ylabel="TPR", title=f"ROC. Класс 1: {positive}")
    for ax in axes:
        ax.legend()
    save_plot(name, fig)

# 1. Сигмоида и метрики вручную

z = np.array([-2., 0., 2.])
sigmoid_table = pd.DataFrame({"оценка": z, "вероятность": expit(z)})
for t in [0.3, 0.5, 0.8]:
    sigmoid_table[f"класс при {t}"] = sigmoid_table["вероятность"].ge(t).astype(int)
save_table("01_сигмоида", sigmoid_table)
print("Потери при p=0,9 и 0,1:", -np.log([0.9, 0.1]))
actual_manual = np.array([1, 0, 1, 0, 0, 1, 0, 0])
prob_manual = np.array([0.90, 0.80, 0.65, 0.55, 0.40, 0.35, 0.20, 0.10])
manual = pd.DataFrame([{"порог": t, **evaluate(actual_manual, prob_manual, t)} for t in [0.3, 0.5, 0.7]])
np.testing.assert_array_equal(manual[["TN", "FP", "FN", "TP"]], [[2, 3, 0, 3], [3, 2, 1, 2], [4, 1, 2, 1]])
np.testing.assert_allclose(manual["F1"], [2/3, 4/7, 2/5])
manual["5FN + FP"] = 5 * manual["FN"] + manual["FP"]
save_table("01_ручные_метрики", manual)
for lower, upper in [(0.5, 0.7), (0.3, 0.5)]:
    changed = np.flatnonzero((prob_manual >= lower) & (prob_manual < upper)) + 1
    print(f"Порог {upper} → {lower}: меняются объекты {changed.tolist()}.")

# 2–3. Учебные данные и исходная логистическая модель

x_values, y_values = make_classification(
    n_samples=1500, n_features=6, n_informative=4, n_redundant=2, n_repeated=0,
    n_clusters_per_class=2, weights=[0.85, 0.15], class_sep=1., flip_y=0.03, random_state=42)
x = pd.DataFrame(x_values * np.array([1., 10., 100., 0.1, 5., 50.]),
                 columns=[f"plant_feature_{i}" for i in range(1, 7)])
y = pd.Series(y_values, name="disease")
work_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
fit_idx, val_idx = train_test_split(work_idx, test_size=0.25, stratify=y.iloc[work_idx], random_state=43)
np.testing.assert_array_equal(np.sort(np.r_[fit_idx, val_idx, test_idx]), np.arange(len(y)))
assert (len(fit_idx), len(val_idx), len(test_idx)) == (900, 300, 300)
x_fit, y_fit = x.iloc[fit_idx].copy(), y.iloc[fit_idx].copy()
x_val, y_val = x.iloc[val_idx].copy(), y.iloc[val_idx].copy()
assert x_fit.notna().all().all() and x_val.notna().all().all()
save_table("02_масштабы", pd.concat({"fit": x_fit.describe(), "val": x_val.describe()}))
save_table("02_доли_классов", pd.DataFrame({"fit": y_fit.value_counts(normalize=True),
                                          "val": y_val.value_counts(normalize=True)}))
folds = list(StratifiedKFold(5, shuffle=True, random_state=44).split(x_fit, y_fit))
for fit, valid in folds:
    assert np.intersect1d(fit, valid).size == 0
    assert set(y_fit.iloc[fit]) == set(y_fit.iloc[valid]) == {0, 1}

dummy = DummyClassifier(strategy="prior").fit(x_fit, y_fit)
dummy_val = probability_one(dummy, x_val)
np.testing.assert_allclose(dummy_val, y_fit.mean())
initial = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(solver="lbfgs", max_iter=3000))])
initial.fit(x_fit, y_fit)
initial_val = probability_one(initial, x_val)
scores = initial.decision_function(x_val)
np.testing.assert_allclose(expit(scores), initial_val)
classifier = initial.named_steps["classifier"]
coefficients = pd.Series(classifier.coef_[0], index=x.columns, name="коэффициент")
print("Классы:", classifier.classes_, "свободный член:", classifier.intercept_, "итерации:", classifier.n_iter_)
save_table("03_коэффициенты", coefficients.to_frame().assign(множитель_шансов=np.exp(coefficients)))
print("Положительный коэффициент:", coefficients.idxmax(), coefficients.max())
print("Отрицательный коэффициент:", coefficients.idxmin(), coefficients.min())
save_table("03_пять_объектов", pd.DataFrame({"факт": y_val, "оценка": scores,
                                           "p класса 1": initial_val, "прогноз": initial_val >= 0.5}).head())
save_table("03_сравнение_ориентира", pd.DataFrame({
    "постоянный": evaluate(y_val, dummy_val), "логистическая C=1": evaluate(y_val, initial_val)
}).T)
ax = coefficients.plot.bar(figsize=(8, 3.8), color="#447786", rot=25)
ax.set(ylabel="Коэффициент при стандартизованном признаке")
save_plot("03_коэффициенты", ax.figure)

# 4. Подбор C

c_grid = np.logspace(-3, 3, 13)
search = GridSearchCV(initial, {"classifier__C": c_grid}, scoring="neg_log_loss", refit=True,
                      cv=folds, return_train_score=True, n_jobs=1, error_score="raise")
search.fit(x_fit, y_fit)
best = search.best_estimator_
result = pd.DataFrame(search.cv_results_)
c_table = pd.DataFrame({"C": result["param_classifier__C"].astype(float),
                        "train log loss": -result["mean_train_score"],
                        "val log loss": -result["mean_test_score"],
                        "val std": result["std_test_score"]})
c_best = float(search.best_params_["classifier__C"])
save_table("04_поиск_C", c_table)
print("Обучений:", len(c_grid)*len(folds)+1, "best_params:", search.best_params_, "best_score:", search.best_score_)
print("Край сетки:", c_best in (c_grid[0], c_grid[-1]))
fig, ax = plt.subplots(figsize=(7.5, 4))
for part in ["train log loss", "val log loss"]:
    ax.semilogx(c_table["C"], c_table[part], "o-", label=part)
ax.axvline(c_best, color="gray", linestyle="--", label="выбранное C")
ax.set(xlabel="C (меньше C — сильнее штраф)", ylabel="Средняя log loss")
ax.legend()
save_plot("04_логпотери", fig)

# 5–6. Стоимость ошибок, PR и ROC

p_val = probability_one(best, x_val)
thresholds = threshold_grid(y_val, p_val)
choice = thresholds.sort_values(["cost", "порог"], ascending=[True, False]).iloc[0]
choice_f1 = thresholds.sort_values(["F1", "порог"], ascending=[False, False]).iloc[0]
selected_threshold = float(choice["порог"])
np.testing.assert_allclose(thresholds["log_loss"], thresholds["log_loss"].iloc[0])
save_table("05_пороги", thresholds)
default_val = evaluate(y_val, p_val)
selected_val = evaluate(y_val, p_val, selected_threshold)
save_table("05_сравнение_порогов", pd.DataFrame([default_val, selected_val], index=["0.50", "Выбранный"]))
print("Прирост TP:", selected_val["TP"]-default_val["TP"], "прирост FP:", selected_val["FP"]-default_val["FP"])
print("Порог по F1:", choice_f1["порог"], "порог по стоимости:", selected_threshold)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for name in ["precision", "recall", "F1"]:
    axes[0].plot(thresholds["порог"], thresholds[name], "o-", label=name)
axes[1].plot(thresholds["порог"], thresholds["cost"], "o-", label="(5FN + FP) / n")
for ax in axes:
    ax.axvline(0.5, color="gray", linestyle=":", label="0.5")
    ax.axvline(selected_threshold, color="black", linestyle="--", label="выбор")
    ax.set_xlabel("Порог")
    ax.legend()
save_plot("05_пороговые_метрики", fig)
ranking_plots(y_val, p_val, "06_PR_и_ROC_val", "больное растение", [0.5, selected_threshold])

# 7. Зафиксированное решение и тест

print(f"До теста: C={c_best:g}, порог={selected_threshold:.2f}, класс 1 — больное растение. "
      "C выбран по CV log loss, порог по минимуму (5FN + FP)/n на val. Данные синтетические.")
x_test, y_test = x.iloc[test_idx].copy(), y.iloc[test_idx].copy()
p_test = probability_one(best, x_test)
test_results = pd.DataFrame({
    "Постоянный, 0.5": evaluate(y_test, probability_one(dummy, x_test), 0.5),
    "Логистический, 0.5": evaluate(y_test, p_test, 0.5),
    "Логистический, выбранный": evaluate(y_test, p_test, selected_threshold),
}).T
save_table("07_тест_растения", test_results)
binary_plot(y_test, p_test, selected_threshold, ["здоровое", "больное"], "07_матрица_ошибок")
cost_test = float(test_results.loc["Логистический, выбранный", "cost"])
cost_default_test = float(test_results.loc["Логистический, 0.5", "cost"])
print(f"Выбранный порог: стоимость на val {selected_val['cost']:.4f}, на тесте {cost_test:.4f}. "
      f"Тест при 0.5: {cost_default_test:.4f}. AUC теста: {roc_auc_score(y_test, p_test):.4f}.")
print("Изменения FN и FP на тесте:",
      test_results.loc["Логистический, выбранный", ["FN", "FP"]]
      - test_results.loc["Логистический, 0.5", ["FN", "FP"]])

# 8. Palmer Penguins и сравнение с Iris

def multiclass(actual, model, features, name):
    probabilities = model.predict_proba(features)
    predicted = model.predict(features)
    classes = model.classes_
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-10)
    np.testing.assert_array_equal(classes[np.argmax(probabilities, axis=1)], predicted)
    examples = pd.DataFrame(probabilities, columns=classes, index=actual.index)
    examples.insert(0, "факт", actual)
    examples["прогноз"] = predicted
    save_table(f"{name}_пять_объектов", examples.head())
    report = classification_report(actual, predicted, labels=classes, output_dict=True, zero_division=0)
    save_table(f"{name}_по_классам", pd.DataFrame(report).T)
    row = {"accuracy": accuracy_score(actual, predicted), "macro-F1": f1_score(actual, predicted, average="macro"),
           "weighted-F1": f1_score(actual, predicted, average="weighted"),
           "log loss": log_loss(actual, probabilities, labels=classes)}
    save_table(f"{name}_метрики", pd.DataFrame([row]))
    matrix = confusion_matrix(actual, predicted, labels=classes)
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(xlabel="Прогноз", ylabel="Факт")
    save_plot(f"{name}_матрица", fig)
    errors = [(str(a), str(b), int(matrix[i, j])) for i, a in enumerate(classes)
              for j, b in enumerate(classes) if i != j and matrix[i, j]]
    print("Перепутанные классы (факт, прогноз, число):", errors)
    return row


penguins = pd.read_csv(data_dir / "penguins.csv")
penguin_columns = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
known = penguins["species"].notna()
print("Palmer Penguins:", len(penguins), "строк. Без метки:", int((~known).sum()))
x_penguins = penguins.loc[known, penguin_columns]
y_penguins = penguins.loc[known, "species"]
xp_fit, xp_test, yp_fit, yp_test = train_test_split(x_penguins, y_penguins, test_size=0.2,
                                                  stratify=y_penguins, random_state=42)
print("Размер теста:", len(xp_test), "Классы обучения:", yp_fit.value_counts().to_dict())
save_table("08_penguins_проверка_признаков", xp_fit.describe().T.assign(пропуски=xp_fit.isna().sum()))
penguin_model = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                          ("classifier", LogisticRegression(solver="lbfgs", C=1., max_iter=2000))])
penguin_score = multiclass(yp_test, penguin_model.fit(xp_fit, yp_fit), xp_test, "08_penguins")

iris = load_iris(as_frame=True)
iris_labels = iris.target.map(dict(enumerate(iris.target_names)))
xi_fit, xi_test, yi_fit, yi_test = train_test_split(iris.data, iris_labels, test_size=0.2,
                                                  stratify=iris_labels, random_state=42)
iris_score = multiclass(yi_test, clone(initial).fit(xi_fit, yi_fit), xi_test, "08_iris")

# Дополнительные мини-задания по матрицам ошибок

examples = [
    ("растения", 0.5, 855, 45, 30, 70, 10),
    ("растения", 0.3, 792, 108, 10, 90, 10),
    ("дефолт", 0.5, 874, 46, 40, 40, 8),
    ("дефолт", 0.2, 782, 138, 16, 64, 8),
    ("пассажиры", 0.5, 100, 20, 24, 56, 1),
    ("пассажиры", 0.3, 84, 36, 12, 68, 1),
]
manual_examples = []
for name, t, tn, fp, fn, tp, weight in examples:
    manual_examples.append({"пример": name, "порог": t, "accuracy": (tn+tp)/(tn+fp+fn+tp),
                            "F1": 2*tp/(2*tp+fn+fp), "стоимость": weight*fn+fp, "равные потери": fn+fp})
save_table("доп_условные_матрицы", pd.DataFrame(manual_examples))

# Дополнительное практическое задание. Титаник

titanic = pd.read_csv(data_dir / "titanic.csv")
numeric = ["Age", "SibSp", "Parch", "Fare"]
categorical = ["Pclass", "Sex", "Embarked"]
known_titanic = titanic["Survived"].notna()
x_titanic = titanic.loc[known_titanic, numeric + categorical]
y_titanic = titanic.loc[known_titanic, "Survived"]
print("Строк:", len(titanic), "нет метки:", int((~known_titanic).sum()),
      "доля выживших:", y_titanic.mean(), "столбцы:", titanic.columns.tolist())
save_table("доп_titanic_пропуски", titanic.isna().sum().rename("пропусков").to_frame())
xt_fit, xt_test, yt_fit, yt_test = train_test_split(x_titanic, y_titanic, test_size=0.2,
                                                  stratify=y_titanic, random_state=42)
prepare_titanic = ColumnTransformer([
    ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("category", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
titanic_model = Pipeline([("prepare", prepare_titanic), ("classifier", LogisticRegression(max_iter=3000))])
titanic_search = GridSearchCV(titanic_model, {"classifier__C": c_grid}, scoring="roc_auc",
                              cv=StratifiedKFold(5, shuffle=True, random_state=42), error_score="raise")
titanic_search.fit(xt_fit, yt_fit)
print("Выбранное C до теста:", titanic_search.best_params_)
titanic_prior = DummyClassifier(strategy="prior").fit(xt_fit, yt_fit)
pt_model = probability_one(titanic_search, xt_test)
pt_dummy = probability_one(titanic_prior, xt_test)
titanic_table = pd.DataFrame({name: {**evaluate(yt_test, probabilities), "ROC-AUC": roc_auc_score(yt_test, probabilities)}
                             for name, probabilities in [("логистическая", pt_model), ("постоянная", pt_dummy)]}).T
save_table("доп_titanic_тест", titanic_table.drop(columns="cost"))
binary_plot(yt_test, pt_model, 0.5, ["погиб", "выжил"], "доп_titanic_матрица")
ranking_plots(yt_test, pt_model, "доп_titanic_PR_ROC", "выжил", [0.5])

# Дополнительные опыты. Вероятности и балансировка

clipped = np.clip(p_val, 1e-8, 1-1e-8)
sharper = expit(2*np.log(clipped/(1-clipped)))
np.testing.assert_array_equal(p_val >= 0.5, sharper >= 0.5)
save_table("доп_усиление_вероятностей", pd.DataFrame([
    {"вариант": name, "AUC": roc_auc_score(y_val, probability),
     "log loss": log_loss(y_val, probability)} for name, probability in [("исходные", p_val), ("резче", sharper)]
]))
balanced = clone(search).set_params(estimator=clone(initial).set_params(classifier__class_weight="balanced"))
balanced.fit(x_fit, y_fit)
balanced_val = probability_one(balanced, x_val)
balanced_candidates = threshold_grid(y_val, balanced_val)
balanced_choice = balanced_candidates.sort_values(["cost", "порог"], ascending=[True, False]).iloc[0]
print("Модель с весами, C:", balanced.best_params_, "выбранный порог:", balanced_choice["порог"])
save_table("доп_балансировка", pd.DataFrame([evaluate(y_val, balanced_val),
     evaluate(y_val, balanced_val, balanced_choice["порог"]), selected_val],
    index=["С весами, 0.50", "С весами, выбранный", "Основная, выбранный"]))

save_summary({"C": c_best, "порог": selected_threshold, "CV log loss": float(-search.best_score_),
              "стоимость val": float(selected_val["cost"]), "стоимость test": cost_test,
              "стоимость test при 0.5": cost_default_test,
              "тест ROC-AUC": float(roc_auc_score(y_test, p_test)),
              "тест log loss": float(log_loss(y_test, p_test)),
              "Penguins": penguin_score, "Iris": iris_score, "Титаник ROC-AUC": float(roc_auc_score(yt_test, pt_model))})
