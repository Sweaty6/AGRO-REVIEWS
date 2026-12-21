# Pandas. Работа с таблицами. Евграфов Артемий Иванович.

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

# Загрузка и проверка данных

staff = pd.read_csv(data_dir / "pandas.csv", sep=";")
staff_excel = pd.read_excel(data_dir / "pandas.xlsx", sheet_name="List1")
assert {"fam", "position", "salary", "age", "experience"}.issubset(staff.columns)
assert staff[["fam", "position", "age", "experience"]].notna().all().all()
print("Пропуски зарплаты:", int(staff["salary"].isna().sum()))
display(staff.head())
print("CSV:", staff.shape, "Excel:", staff_excel.shape)
staff.info()

# Индексация, фильтрация и быстрая статистика

display(staff.loc[staff["age"] < 40, ["fam", "age", "salary"]].sort_values("salary", ascending=False))
display(staff.iloc[:3, :4])
save_table("01_описательная_статистика", staff[["salary", "age", "experience"]].describe())

fig, ax = plt.subplots(figsize=(7, 3.6))
staff["salary"].plot.hist(bins=9, ax=ax, color="#427388")
ax.set(xlabel="Зарплата, руб.", ylabel="Число сотрудников", title="Распределение зарплаты")
save_plot("01_зарплата", fig)

# Группировка. Задания 1–4

by_position = staff.groupby("position")
save_table("02_средняя_зарплата_по_должностям", by_position[["salary"]].mean())
save_table("03_средний_возраст_по_должностям", by_position[["age"]].mean())
save_table("04_средняя_зарплата_по_стажу", staff.groupby("experience")[["salary"]].mean())
save_table("05_средняя_зарплата_и_стаж", by_position.agg(
    mean_salary=("salary", "mean"), mean_experience=("experience", "mean")))

# Сводные таблицы. Задания 5–10

salary_position_experience = staff.pivot_table(values="salary", index="position",
                                               columns="experience", aggfunc="mean")
counts_position_experience = staff.pivot_table(values="fam", index="position",
                                               columns="experience", aggfunc="count", fill_value=0)
salary_position_age = staff.pivot_table(values="salary", index="position", columns="age", aggfunc="mean")
multi = staff.pivot_table(values=["salary", "experience"], index="position", aggfunc=["mean"])
salary_name_position = staff.pivot_table(values="salary", index="fam", columns="position",
                                         aggfunc="mean", fill_value=0)
counts_experience_position = staff.pivot_table(values="fam", index="experience",
                                               columns="position", aggfunc="count", fill_value=0)

save_table("06_должность_стаж_зарплата", salary_position_experience)
save_table("07_должность_стаж_число", counts_position_experience)
save_table("08_должность_возраст_зарплата", salary_position_age)
save_table("09_среднее_многоуровневые_столбцы", multi)
save_table("10_фамилия_должность_зарплата", salary_name_position)
save_table("11_стаж_должность_число", counts_experience_position)

worker_position = next(position for position in salary_position_age.index
                       if position.casefold() == "рабочий")
workers_age = salary_position_age.loc[worker_position].dropna()
best_age = int(workers_age.idxmax())
only_workers = counts_experience_position[worker_position].eq(counts_experience_position.sum(axis=1))
both = counts_experience_position[worker_position].gt(0) & ~only_workers
print(f"Максимальная средняя зарплата рабочих: {workers_age.max():.2f} руб., возраст {best_age} лет.")
print("Только рабочие, стаж:", counts_experience_position.index[only_workers].tolist())
print("Рабочие и другие должности, стаж:", counts_experience_position.index[both].tolist())
print("Есть только другие должности, стаж:",
      counts_experience_position.index[counts_experience_position[worker_position].eq(0)].tolist())

# Соединение и склеивание. Задания 1–5

bonuses = pd.DataFrame({
    "fam": ["Иванов", "Петров", "Сидоров", "Кустов"],
    "bonus": [15000, 10000, 5000, 3500],
})
staff_bonus = staff.merge(bonuses, on="fam", how="left", validate="many_to_one")
staff_bonus["total_income"] = staff_bonus["salary"] + staff_bonus["bonus"].fillna(0)
save_table("12_сотрудники_и_премии", staff_bonus)
assert len(staff_bonus) == len(staff)
unknown = staff_bonus["bonus"].isna()
pd.testing.assert_series_equal(staff_bonus.loc[unknown, "total_income"],
                               staff_bonus.loc[unknown, "salary"], check_names=False)

double_staff = pd.concat([staff, staff], ignore_index=True)
young = staff[staff["age"] < 40]
older = staff[staff["age"] >= 40]
joined = pd.concat([young, older]).sort_index()
pd.testing.assert_frame_equal(joined, staff)
print("Исходная и удвоенная таблицы:", staff.shape, double_staff.shape)
print("Моложе 40:", len(young), "40 и старше:", len(older), "после объединения:", len(joined))
save_table("13_доход_должность_стаж", staff_bonus.pivot_table(values="total_income",
           index="position", columns="experience", aggfunc="mean"))

pandas_summary = {"сотрудников": len(staff), "строк после удвоения": len(double_staff),
                  "сотрудников с премией": int(staff_bonus["bonus"].notna().sum()),
                  "пропусков зарплаты": int(staff["salary"].isna().sum()),
                  "возраст с максимальной средней зарплатой рабочих": best_age,
                  "максимальная средняя зарплата рабочих": float(workers_age.max()),
                  "стаж только у рабочих": counts_experience_position.index[only_workers].tolist(),
                  "стаж у рабочих и других должностей": counts_experience_position.index[both].tolist()}

# Вывод

# Дополнительные задачи 4.8. Объявления об аренде в районе Сан-Франциско

rent = pd.read_csv(data_dir / "sf_rent_original.csv.gz")
rent_shape = rent.shape
assert rent_shape == (200796, 11)
assert rent["post_id"].is_unique and rent.columns[6] == "price"
display(rent.head())
geo = rent[["county", "city", "nhood"]].nunique()
occupied = rent[["beds", "baths"]].count()
seventh = rent.iloc[1987, 6]
rent_2011 = rent[rent["year"] == 2011]
top_cities = rent_2011["city"].value_counts().head(3)
max_price = rent_2011["price"].max()
expensive = rent_2011[rent_2011["price"].eq(max_price)]
rent["price_per_meter"] = rent["price"] / (rent["sqft"].where(rent["sqft"].gt(0)) * 0.09290304)
oakland_year = rent[rent["city"].eq("oakland")].groupby("year")["price_per_meter"].mean()
cheapest_year = int(oakland_year.idxmin())
rent["len_title"] = rent["title"].str.len()
longest = rent.loc[rent["len_title"].idxmax(), ["city", "year", "len_title"]]
with_area = rent.loc[rent["sqft"].notna(), "price"].median()
without_area = rent.loc[rent["sqft"].isna(), "price"].median()
median_gap = int(with_area - without_area)

answers = pd.DataFrame([
    ("2. Размер", str(rent_shape)),
    ("3. Округа, города, районы", ", ".join(map(str, geo.tolist()))),
    ("4. Заполненные beds и baths", ", ".join(map(str, occupied.tolist()))),
    ("5. Строка 1987, столбец 7", str(seventh)),
    ("6. Три города 2011 года", ", ".join(top_cities.index)),
    ("7. Район самой дорогой аренды в 2011 г.", ", ".join(expensive["nhood"].dropna().unique())),
    ("8. Минимальная средняя цена за м² в Oakland, год", str(cheapest_year)),
    ("9. Город и год самого длинного заголовка", f"{longest['city']}, {longest['year']}"),
    ("10. Разница медиан, долларов", str(median_gap)),
], columns=["Шаг", "Ответ"])
save_table("14_аренда_Сан_Франциско_ответы", answers)
save_table("15_города_в_2011", top_cities.rename("объявлений").to_frame())
save_table("16_Окленд_цена_м2", oakland_year.rename("долларов за м²").to_frame())
print(f"Медиана с указанной площадью — {with_area:g}, без площади — {without_area:g}.")
pandas_summary.update({"аренда строк": len(rent), "округа города районы": geo.tolist(),
                       "комнаты и ванные заполнены": occupied.tolist(), "цена в строке 1987": float(seventh),
                       "топ городов аренды 2011": top_cities.index.tolist(),
                       "район максимальной цены 2011": expensive["nhood"].dropna().unique().tolist(),
                       "год минимальной цены м2 Окленд": cheapest_year,
                       "город самого длинного заголовка": str(longest["city"]),
                       "год самого длинного заголовка": int(longest["year"]), "разница медиан аренды": median_gap})
save_summary(pandas_summary)
