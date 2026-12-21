# Анализ объявлений о продаже квартир. Евграфов Артемий Иванович.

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

# 1. Загрузка и первичная проверка

raw = pd.read_csv(data_dir / "real_estate_data.csv", sep="\t")
display(raw.head())
raw.info()
missing_before = raw.isna().sum().rename("Пропусков до обработки")
save_table("01_пропуски_до_обработки", missing_before.to_frame())
print("Размер исходной таблицы:", raw.shape)

# 2. Предобработка

data = raw.drop_duplicates().copy()
duplicate_count = len(raw) - len(data)
data["first_day_exposition"] = pd.to_datetime(data["first_day_exposition"], errors="coerce")
data["is_apartment"] = data["is_apartment"].astype("boolean")
data["floors_total"] = data["floors_total"].astype("Int64")
data["balcony"] = data["balcony"].fillna(0).astype("Int64")
data["locality_name"] = (data["locality_name"].astype("string").str.strip()
                         .str.replace(r"\s+", " ", regex=True).str.replace("ё", "е"))
usable = (data["last_price"] > 0) & (data["total_area"] > 0) & data["first_day_exposition"].notna()
usable &= data["floor"].gt(0) & data["floor"].le(data["floors_total"]).fillna(True)
invalid_rows = int((~usable).sum())
data = data.loc[usable].copy()

height = data["ceiling_height"].copy()
decimal_shift = height.between(20, 50)
height.loc[decimal_shift] = height.loc[decimal_shift] / 10
height = height.where(height.between(2, 6))
data["ceiling_was_missing"] = height.isna()
by_floors = height.groupby(data["floors_total"]).transform("median")
data["ceiling_height"] = height.fillna(by_floors).fillna(height.median())

for column in ["living_area", "kitchen_area"]:
    area = data[column].where(data[column].gt(0) & data[column].le(data["total_area"]))
    share = area / data["total_area"]
    typical = share.groupby(data["rooms"]).transform("median").fillna(share.median())
    estimate = data["total_area"] * typical
    data[column] = area.fillna(estimate)

data.loc[data["days_exposition"].le(0), "days_exposition"] = np.nan
missing_after = data[raw.columns].isna().sum().rename("Пропусков после обработки")
save_table("02_сравнение_пропусков", pd.concat([missing_before, missing_after], axis=1))
print("Удалено точных дубликатов:", duplicate_count)
print("Строк с непригодной ценой, площадью, датой или этажом:", invalid_rows)
print("Высот с исправленным десятичным разрядом:", int(decimal_shift.sum()))
print("Высот, заменённых медианой:", int(data["ceiling_was_missing"].sum()))

# 3. Новые признаки

data["price_m2"] = data["last_price"] / data["total_area"]
data["weekday"] = data["first_day_exposition"].dt.dayofweek
data["month"] = data["first_day_exposition"].dt.month
data["year"] = data["first_day_exposition"].dt.year
data["floor_type"] = np.select(
    [data["floor"].eq(1).to_numpy(), data["floor"].eq(data["floors_total"]).fillna(False).to_numpy(dtype=bool)],
    ["первый", "последний"], default="другой")
data.loc[data["floors_total"].isna() & data["floor"].ne(1), "floor_type"] = "неизвестно"
data["living_share"] = data["living_area"] / data["total_area"]
data["kitchen_share"] = data["kitchen_area"] / data["total_area"]
data["center_km"] = data["cityCenters_nearest"] / 1000
display(data[["price_m2", "weekday", "month", "year", "floor_type", "living_share", "kitchen_share"]].head())

# 4. Распределения и длительность размещения

days = data["days_exposition"].dropna()
first_quartile, third_quartile = days.quantile([0.25, 0.75])
long_days = third_quartile + 1.5 * (third_quartile - first_quartile)
save_table("03_сроки_публикации", pd.Series({
    "известных сроков": len(days), "среднее": days.mean(), "медиана": days.median(),
    "граница быстрого снятия": first_quartile, "граница долгого размещения": long_days
}, name="дни или количество").to_frame())
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(days, bins=45, color="#548498")
ax.axvline(days.median(), color="#394957", label="медиана")
ax.axvline(long_days, color="#ae5926", label="граница долгого размещения")
ax.set(xlabel="Дней от публикации до снятия", ylabel="Количество", title="Срок размещения")
ax.legend()
save_plot("03_длительность", fig)

# 5. Редкие значения и распределения

columns = ["last_price", "total_area"]
limits = data[columns].quantile([0.005, 0.995])
keep = data["rooms"].between(0, 8)
for column in columns:
    keep &= data[column].between(limits.loc[0.005, column], limits.loc[0.995, column])
market = data.loc[keep].copy()
save_table("04_границы_для_очистки", limits)
print("Редких записей за границами:", len(data) - len(market))
statistics = market[["total_area", "last_price", "rooms", "ceiling_height"]].describe()
save_table("05_параметры_жилья", statistics)
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, column, label in zip(axes.flat, statistics.columns,
                            ["Общая площадь, м²", "Цена, млн руб.", "Число комнат", "Потолки, м"]):
    observations = market[column] / 1e6 if column == "last_price" else market[column]
    if column == "ceiling_height":
        observations = observations.loc[~market["ceiling_was_missing"]]
    ax.hist(observations, bins=25 if column != "rooms" else np.arange(-0.5, 9.5), color="#4d8392")
    ax.set(xlabel=label, ylabel="Число объявлений")
save_plot("05_распределения", fig)

# 6. Связи с ценой

price_links = ["total_area", "living_area", "kitchen_area", "price_m2", "rooms", "center_km", "ceiling_height"]
correlations = market[price_links + ["last_price"]].corr()["last_price"].drop("last_price")
save_table("06_корреляции_с_ценой", correlations.rename("Пирсон").to_frame())
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, column, label in zip(axes.flat, ["total_area", "price_m2", "rooms", "center_km"],
                            ["Площадь, м²", "Цена за м², руб.", "Комнаты", "До центра, км"]):
    ax.scatter(market[column], market["last_price"] / 1e6, s=4, alpha=0.15)
    ax.set(xlabel=label, ylabel="Цена, млн руб.")
save_plot("06_цена_диаграммы", fig)

grouped_prices = {}
for column in ("floor_type", "weekday", "month", "year"):
    grouped = market.groupby(column)["last_price"].agg(["size", "median", "mean"])
    grouped_prices[column] = grouped
    save_table(f"07_цена_{column}", grouped)

fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for ax, (column, label) in zip(axes.flat, [
    ("floor_type", "Этаж"), ("weekday", "День недели (0 = понедельник)"),
    ("month", "Месяц"), ("year", "Год"),
]):
    (grouped_prices[column]["median"] / 1e6).plot.bar(ax=ax, color="#4d8392", rot=0)
    ax.set(xlabel=label, ylabel="Медиана цены, млн руб.")
save_plot("07_цена_этаж_дата", fig)

# 7. Десять населённых пунктов

places = market.groupby("locality_name").agg(
    count=("last_price", "size"), mean_m2=("price_m2", "mean"))
top_places = places.sort_values("count", ascending=False).head(10).sort_values("mean_m2", ascending=False)
save_table("08_топ_10_населенных_пунктов", top_places)
print(f"Дороже всех в десятке: {top_places.index[0]}, {top_places.iloc[0]['mean_m2']:.0f} руб./м².")
print(f"Дешевле всех в десятке: {top_places.index[-1]}, {top_places.iloc[-1]['mean_m2']:.0f} руб./м².")

# 8. Где цена резко меняется в Санкт-Петербурге

city = market.loc[market["locality_name"].eq("Санкт-Петербург") & market["center_km"].notna()].copy()
city["km_round"] = city["center_km"].round().astype(int)
by_km = city.groupby("km_round")["last_price"].agg(["size", "mean", "median"]).sort_index()
save_table("09_петербург_цена_по_километрам", by_km)
enough = by_km["mean"].where(by_km["size"] >= 30)
drops = []
for km in range(2, 16):
    before = enough.reindex(range(km - 2, km + 1))
    after = enough.reindex(range(km + 1, km + 4))
    if before.notna().all() and after.notna().all():
        falls = (before.mean() - after.mean()) / before.mean()
        drops.append({"Граница, км": km, "Относительное падение": falls})
breaks = pd.DataFrame(drops).set_index("Граница, км")
center_limit = int(breaks["Относительное падение"].idxmax())
save_table("10_сравнение_границ_центра", breaks)
print("Граница центра по выбранному правилу:", center_limit, "км")
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(by_km.index, by_km["mean"] / 1e6, "o-", label="среднее по километру")
ax.axvline(center_limit + 0.5, color="#ad592e", linestyle="--", label="граница округлённых км")
ax.set(xlabel="Округлённое расстояние до центра, км", ylabel="Средняя цена, млн руб.")
ax.legend()
save_plot("09_цена_по_расстоянию", fig)

# 9. Квартиры в центральной зоне

center = city[city["km_round"].le(center_limit)]
rest = city[city["km_round"].gt(center_limit)]
segments = {"Вся выборка": market, "Центр Петербурга": center, "Остальной Петербург": rest}
comparison = pd.DataFrame({
    label: subset[["last_price", "price_m2", "total_area", "rooms", "ceiling_height"]].median()
    for label, subset in segments.items()
})
comparison.loc["Число объявлений"] = [len(segment) for segment in segments.values()]
save_table("11_сравнение_центра", comparison)
relationship = pd.DataFrame({
    label: subset[price_links + ["last_price"]].corr()["last_price"].drop("last_price")
    for label, subset in segments.items()
})
save_table("12_связи_цены_в_сегментах", relationship)
for column in ("rooms", "floor_type", "weekday", "month", "year"):
    by_center = center.groupby(column)["last_price"].agg(["size", "median"])
    save_table(f"13_центр_{column}", by_center)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for subset, label in [(center, "центр"), (rest, "остальной Петербург")]:
    axes[0].hist(subset["total_area"], bins=np.arange(0, 241, 10), density=True, alpha=0.45, label=label)
    axes[1].scatter(subset["center_km"], subset["last_price"] / 1e6, alpha=0.16, s=5, label=label)
axes[0].set(xlabel="Площадь, м²", ylabel="Плотность")
axes[1].set(xlabel="Расстояние, км", ylabel="Цена, млн руб.")
for ax in axes:
    ax.legend()
save_plot("11_сравнение_центра_графики", fig)

print(f"Медиана срока: {days.median():.0f} дн., среднее: {days.mean():.1f} дн.")
print(f"Связь площади с ценой во всей выборке: r={correlations['total_area']:.3f}.")
print("Медианы цены по этажам, руб.:", grouped_prices["floor_type"]["median"].round().to_dict())
print(f"Цена в центре, медиана: {center['last_price'].median():,.0f} руб.; "
      f"в остальном Петербурге: {rest['last_price'].median():,.0f} руб.")
print(f"Связь площади с ценой в центре: r={relationship.loc['total_area', 'Центр Петербурга']:.3f}; "
      f"с расстоянием до центра: r={relationship.loc['center_km', 'Центр Петербурга']:.3f}.")

save_summary({"исходных объявлений": len(raw), "оставлено для сравнения": len(market),
              "точных дубликатов": duplicate_count, "редких записей": len(data)-len(market),
              "медиана дней": float(days.median()), "среднее дней": float(days.mean()),
              "r цены и площади": float(correlations["total_area"]),
              "r цены и расстояния": float(correlations["center_km"]),
              "самый дорогой город в топ-10": str(top_places.index[0]),
              "самый дешевый город в топ-10": str(top_places.index[-1]),
              "центр до округленного км": center_limit,
              "медиана цены в центре": float(center["last_price"].median()),
              "медиана цены вне центра": float(rest["last_price"].median()),
              "r цены и площади в центре": float(relationship.loc["total_area", "Центр Петербурга"])})

# Вывод
