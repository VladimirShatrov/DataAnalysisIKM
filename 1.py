import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

# --------------------------------------------------
# Настройки
# --------------------------------------------------
sns.set_theme(style="whitegrid")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# --------------------------------------------------
# 1. Загрузка данных
# --------------------------------------------------
file_path = '/home/vova/Рабочий стол/python/ikm/f1_data_2023_2025.csv'
df = pd.read_csv(file_path)

print('--- 1 Первые строки данных ---')
print(df.head())

# --------------------------------------------------
# 2. Анализ пропусков
# --------------------------------------------------
print('\n--- 2 Анализ пропущенных данных ---')
print(df.count())

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna('Unknown')
    else:
        df[col] = df[col].fillna(df[col].median())

# --------------------------------------------------
# 3. Типы признаков
# --------------------------------------------------
#df['position'] = pd.to_numeric(df['position'], errors='coerce').fillna(0).astype(int)

print('\n--- 3 Типы признаков ---')
print(df.dtypes)

# --------------------------------------------------
# 4. Фильтрация
# --------------------------------------------------
print('\n--- 4 Подиумы в 2025 ---')
podium_drivers_2025 = df[
    (df['season'] == 2025) & (df['position'].isin([1, 2, 3]))
]['driver_name'].unique()
print(pd.Series(podium_drivers_2025))

print('\n--- 4 Хэмилтон с 0 очков ---')
ham_zero = df[(df['driver_name'] == 'Lewis Hamilton') & (df['points'] == 0)]
print(ham_zero[['season', 'race_name', 'status']].reset_index(drop=True))

# --------------------------------------------------
# 5. Агрегации
# --------------------------------------------------
print('\n--- 5 Агрегации ---')
print(f"Средний балл Макса Ферстаппена: {df[df['driver_name']=='Max Verstappen']['points'].mean():.2f}")
print(f"Количество уникальных трасс: {df['locality'].nunique()}")

# --------------------------------------------------
# 6. Макс / Мин
# --------------------------------------------------
print('\n--- 6 Макс / Мин ---')
print(df.groupby('driver_name')['points'].sum().nlargest(5))

mclaren = df[df['constructor'].str.contains('McLaren', case=False)]
worst_mcl = mclaren.nlargest(int(len(mclaren) * 0.05) + 1, 'grid')
print(worst_mcl[['driver_name', 'grid']])

# --------------------------------------------------
# 7. Столбчатая диаграмма
# --------------------------------------------------
plt.figure(figsize=(12, 6))
df['constructor'].value_counts().plot(kind='bar')
plt.title('Количество заездов по конструкторам')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 8. Круговая диаграмма (объединение редких статусов)
# --------------------------------------------------

# Подсчёт долей статусов
status_counts = df['status'].value_counts(normalize=True)

# Статусы реже 1%
rare_statuses = status_counts[status_counts < 0.01].index

# Замена редких статусов на 'Others'
df_pie = df.copy()
df_pie['status_grouped'] = df_pie['status'].replace(rare_statuses, 'Others')

# Итоговое распределение
final_counts = df_pie['status_grouped'].value_counts()

plt.figure(figsize=(8, 8))
final_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title('Распределение статусов финиша (редкие объединены в Others)')
plt.ylabel('')
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 9. Группировка
# --------------------------------------------------
print('\n--- 9 Группировка ---')
print(
    df.groupby('constructor')
      .agg({'points': 'mean', 'grid': 'max'})
      .sort_values(by='points', ascending=False)
)

# --------------------------------------------------
# 10. Новый признак
# --------------------------------------------------
df['is_podium_zone'] = ((df['position'] <= 3) & (df['position'] > 0)).astype(int)
print(df[['position', 'is_podium_zone']].head(10))

# --------------------------------------------------
# 11. Связи признаков
# --------------------------------------------------
sns.pairplot(df[['grid', 'position', 'points']], diag_kind='kde')
plt.show()

# --------------------------------------------------
# 12. Boxplot и выбросы
# --------------------------------------------------
plt.figure(figsize=(15, 5))
for i, col in enumerate(['grid', 'position', 'points']):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(y=df[col])
    plt.title(col)
plt.tight_layout()
plt.show()

Q1, Q3 = df['points'].quantile([0.25, 0.75])
IQR = Q3 - Q1
upper_limit = Q3 + 1.5 * IQR
max_normal = df[df['points'] <= upper_limit]['points'].max()
df.loc[df['points'] > upper_limit, 'points'] = max_normal

print(f'Выбросы points заменены на {max_normal}')

# ==================================================
# МАШИННОЕ ОБУЧЕНИЕ
# ==================================================

# --------------------------------------------------
# 13–14. Постановка задачи и признаки
# --------------------------------------------------
target = 'points'

numeric_features = ['grid', 'season']
categorical_features = ['constructor']

X = df[numeric_features + categorical_features]
y = df[target]

# --------------------------------------------------
# 15–16. Кодирование и нормализация
# --------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ]
)

# --------------------------------------------------
# 17. Train / Test
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 18. Модели
# --------------------------------------------------
poly_model = Pipeline([
    ('prep', preprocessor),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('model', LinearRegression())
])

ridge_model = Pipeline([
    ('prep', preprocessor),
    ('model', Ridge(alpha=1.0))
])

poly_model.fit(X_train, y_train)
ridge_model.fit(X_train, y_train)

y_pred_poly = poly_model.predict(X_test)
y_pred_ridge = ridge_model.predict(X_test)

print("\n--- Прогнозные значения (points) для первых 20 объектов ---")
results_df = pd.DataFrame({
    'Реальные очки': y_test.values,
    'Прогноз Poly': y_pred_poly,
    'Прогноз Ridge': y_pred_ridge
})
print(results_df.head(20).round(2).reset_index(drop=True))

# --------------------------------------------------
# 19. Метрики (TRAIN + TEST)
# --------------------------------------------------
def print_metrics(name, model):
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    print(f'\n{name}')
    print(f'Train RMSE: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}')
    print(f'Test  RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}')
    print(f'Train R2  : {r2_score(y_train, y_train_pred):.4f}')
    print(f'Test  R2  : {r2_score(y_test, y_test_pred):.4f}')

print('\n--- Метрики качества моделей ---')
print_metrics('Polynomial Regression (degree=2)', poly_model)
print_metrics('Ridge Regression', ridge_model)

# --------------------------------------------------
# 20. Анализ гиперпараметров (R2 и RMSE)
# --------------------------------------------------

# ---------- Polynomial Regression: degree ----------
degrees = [1, 2, 3, 4]
poly_r2 = []
poly_rmse = []

for d in degrees:
    model = Pipeline([
        ('prep', preprocessor),
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('model', LinearRegression())
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    poly_r2.append(r2_score(y_test, y_pred))
    poly_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred)))

# ---------- Ridge Regression: alpha ----------
alphas = np.logspace(-2, 3, 20)
ridge_r2 = []
ridge_rmse = []

for a in alphas:
    model = Pipeline([
        ('prep', preprocessor),
        ('model', Ridge(alpha=a))
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    ridge_r2.append(r2_score(y_test, y_pred))
    ridge_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred)))

# ---------- Визуализация ----------
plt.figure(figsize=(16, 10))

# Polynomial R2
plt.subplot(2, 2, 1)
plt.plot(degrees, poly_r2, marker='o')
plt.title('Polynomial Regression: R2 vs Degree')
plt.xlabel('Degree')
plt.ylabel('R2')

# Polynomial RMSE
plt.subplot(2, 2, 2)
plt.plot(degrees, poly_rmse, marker='o')
plt.title('Polynomial Regression: RMSE vs Degree')
plt.xlabel('Degree')
plt.ylabel('RMSE')

# Ridge R2
plt.subplot(2, 2, 3)
plt.plot(alphas, ridge_r2, marker='o')
plt.xscale('log')
plt.title('Ridge Regression: R2 vs Alpha')
plt.xlabel('Alpha')
plt.ylabel('R2')

# Ridge RMSE
plt.subplot(2, 2, 4)
plt.plot(alphas, ridge_rmse, marker='o')
plt.xscale('log')
plt.title('Ridge Regression: RMSE vs Alpha')
plt.xlabel('Alpha')
plt.ylabel('RMSE')

plt.tight_layout()
plt.show()

