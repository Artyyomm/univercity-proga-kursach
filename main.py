"""
Информационно-аналитическая система «Производитель промышленного оборудования» (Вариант 15)
"""

import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.optimize import linprog
import matplotlib.pyplot as plt

# Проверка наличия библиотеки визуализации для безопасного импорта
try:
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("ВНИМАНИЕ: библиотека matplotlib не установлена. Графики не будут отображаться.")
    print("Для установки выполните: pip install matplotlib")


class ProductSample:
    """Модель данных образца продукции. Хранит название, тип, характеристики и рассчитанный уровень."""
    def __init__(self, name, product_type):
        self.name = name
        self.product_type = product_type
        self.characteristics = {}
        self.technical_level = 0.0

    def add_characteristic(self, char_name, value, weight=1.0):
        """Добавляет характеристику с указанием значения и весового коэффициента."""
        self.characteristics[char_name] = {'value': float(value), 'weight': float(weight)}


class DataManager:
    """Класс для управления сохранением и загрузкой данных в формате JSON."""
    @staticmethod
    def save_to_json(samples, filename='data_products.json'):
        """Сериализует список образцов в JSON-файл с сохранением структуры и рассчитанных уровней."""
        data = []
        for s in samples:
            data.append({
                'name': s.name,
                'product_type': s.product_type,
                'characteristics': s.characteristics,
                'technical_level': s.technical_level
            })
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Данные сохранены в {filename}")

    @staticmethod
    def load_from_json(filename='data_products.json'):
        """Десериализует данные из JSON. При отсутствии файла возвращает пустой список."""
        if not os.path.exists(filename):
            print(f"Файл {filename} не найден.")
            return []
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        samples = []
        for item in data:
            s = ProductSample(item['name'], item['product_type'])
            s.characteristics = item['characteristics']
            s.technical_level = item.get('technical_level', 0.0)
            samples.append(s)
        print(f"Загружено {len(samples)} образцов из {filename}")
        return samples


class TechLevelCalculator:
    """Расчёт технического уровня методом свёртки относительных характеристик с весовыми коэффициентами."""
    def __init__(self):
        # Эталонные (базовые) значения по рынку для нормирования
        self.base_values = {
            'Промышленные печи': {
                'Макс. температура (C)': 1200, 'Мощность нагрева (кВт)': 500,
                'Объем камеры (м3)': 2.5, 'Точность (C)': 5, 'КПД (%)': 85
            },
            'Компрессоры': {
                'Производительность (м3/мин)': 5.0, 'Давление (бар)': 10,
                'Уровень шума (дБ)': 75, 'Потребляемая мощность (кВт)': 30, 'Ресурс (ч)': 20000
            },
            'Прессы': {
                'Усилие (тс)': 100, 'Ход ползуна (мм)': 300,
                'Точность позиционирования (мм)': 0.1, 'Скорость цикла (уд/мин)': 15, 'Класс защиты (IP)': 54
            }
        }
        # Весовые коэффициенты важности параметров (экспертная оценка)
        self.weights = {
            'Промышленные печи': {
                'Макс. температура (C)': 1.5, 'Мощность нагрева (кВт)': 1.0,
                'Объем камеры (м3)': 0.8, 'Точность (C)': 1.2, 'КПД (%)': 1.5
            },
            'Компрессоры': {
                'Производительность (м3/мин)': 1.5, 'Давление (бар)': 1.0,
                'Уровень шума (дБ)': 1.2, 'Потребляемая мощность (кВт)': 1.1, 'Ресурс (ч)': 1.4
            },
            'Прессы': {
                'Усилие (тс)': 1.5, 'Ход ползуна (мм)': 0.8,
                'Точность позиционирования (мм)': 1.3, 'Скорость цикла (уд/мин)': 1.0, 'Класс защиты (IP)': 1.1
            }
        }
        # Параметры, где меньшее значение означает лучшее качество (инверсия при нормировании)
        self.lower_is_better = [
            'Точность (C)', 'Уровень шума (дБ)', 'Потребляемая мощность (кВт)', 'Точность позиционирования (мм)'
        ]

    def calculate_technical_level(self, sample):
        """
        Рассчитывает интегральный технический уровень.
        Формула: Q = Σ(K_i * w_i) / Σ(w_i), где K_i = P_i / P_base (или P_base / P_i для lower_is_better)
        """
        base = self.base_values.get(sample.product_type, {})
        weights = self.weights.get(sample.product_type, {})
        total_weight = 0.0
        weighted_sum = 0.0

        for char_name, char_data in sample.characteristics.items():
            value = char_data['value']
            base_val = base.get(char_name, 1.0)
            if base_val == 0 or value == 0:
                continue

            # Нормирование относительно базового значения
            if char_name in self.lower_is_better:
                rel = base_val / value
            else:
                rel = value / base_val

            w = weights.get(char_name, 1.0)
            weighted_sum += rel * w
            total_weight += w

        sample.technical_level = round(weighted_sum / total_weight, 3) if total_weight > 0 else 0.0
        return sample.technical_level


class ForecastEngine:
    """Модуль прогнозирования: анализ корреляций, обучение регрессионных моделей, автовыбор лучшей."""
    def __init__(self):
        self.df = None
        self.model = None
        self.poly = None
        self.selected_feature = None
        self.model_type = ''
        self.best_feature = ''

    def load_data(self, filepath='Factory_app.csv'):
        """Загружает датасет из CSV-файла с помощью pandas."""
        if not os.path.exists(filepath):
            print(f"Ошибка: файл {filepath} не найден в текущей директории.")
            return False
        self.df = pd.read_csv(filepath)
        print(f"Датасет загружен: {len(self.df)} записей.")
        return True

    def auto_select_model(self):
        """
        Автоматический выбор признака и модели регрессии.
        Исключает бинарные признаки. Сравнивает линейную и полиномиальную модели по R², MAE, RMSE.
        """
        if self.df is None:
            return False

        target = 'monthly_industrial_equipment_production'
        # Список признаков для анализа (бинарный is_large_order исключён программно)
        features = ['steel_alloy_price', 'hydraulic_system_price',
                    'factory_maintenance_level', 'avg_technician_experience']

        print("\n" + "=" * 60)
        print("КОРРЕЛЯЦИОННЫЙ АНАЛИЗ ПРИЗНАКОВ")
        print("=" * 60)

        correlations = {f: abs(self.df[f].corr(self.df[target])) for f in features}
        for feat, corr in sorted(correlations.items(), key=lambda x: x[1], reverse=True):
            print(f"  {feat:<35} | {corr:.4f}")

        # Автоматический выбор признака с максимальной корреляцией
        self.best_feature = max(correlations, key=correlations.get)
        print(f"\nАвтоматически выбран признак: {self.best_feature} (корреляция {correlations[self.best_feature]:.3f})")
        self.selected_feature = self.best_feature

        X = self.df[[self.selected_feature]].values
        y = self.df[target].values

        # Обучение линейной модели
        lin_reg = LinearRegression()
        lin_reg.fit(X, y)
        y_pred_lin = lin_reg.predict(X)
        r2_lin = r2_score(y, y_pred_lin)
        mae_lin = mean_absolute_error(y, y_pred_lin)
        rmse_lin = np.sqrt(mean_squared_error(y, y_pred_lin))

        # Обучение полиномиальной модели (степень 2)
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        poly_reg = LinearRegression()
        poly_reg.fit(X_poly, y)
        y_pred_poly = poly_reg.predict(X_poly)
        r2_poly = r2_score(y, y_pred_poly)
        mae_poly = mean_absolute_error(y, y_pred_poly)
        rmse_poly = np.sqrt(mean_squared_error(y, y_pred_poly))

        print("\nМетрики качества моделей:")
        print(f"  Линейная:       R2={r2_lin:.4f}, MAE={mae_lin:.2f}, RMSE={rmse_lin:.2f}")
        print(f"  Полиномиальная: R2={r2_poly:.4f}, MAE={mae_poly:.2f}, RMSE={rmse_poly:.2f}")

        # Критерий выбора: максимальный R² при минимальном RMSE
        if r2_poly > r2_lin and rmse_poly < rmse_lin:
            self.model = poly_reg
            self.poly = poly
            self.model_type = 'poly'
            print("\nАвтоматически выбрана ПОЛИНОМИАЛЬНАЯ модель.")
        else:
            self.model = lin_reg
            self.poly = None
            self.model_type = 'linear'
            print("\nАвтоматически выбрана ЛИНЕЙНАЯ модель.")

        # Вывод итогового уравнения регрессии с реальными коэффициентами
        if self.model_type == 'linear':
            coef = self.model.coef_[0]
            intercept = self.model.intercept_
            print(f"\nУравнение регрессии: Y = {coef:.4f}*X + {intercept:.4f}")
        else:
            coef0, coef1, coef2 = self.model.coef_
            print(f"\nУравнение регрессии: Y = {coef2:.6f}*X^2 + {coef1:.4f}*X + {coef0:.4f}")

        # Генерация точек для построения графика тренда
        X_test = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
        y_test = self.model.predict(self.poly.transform(X_test)) if self.model_type == 'poly' else self.model.predict(X_test)

        return X, y, X_test, y_test, r2_poly if self.model_type == 'poly' else r2_lin

    def predict_single(self, feature_value):
        """Точечный прогноз целевого показателя для заданного значения признака."""
        if self.model is None:
            print("Модель еще не обучена. Сначала выберите пункт 'Анализ и выбор модели'.")
            return
        X_val = np.array([[feature_value]])
        if self.model_type == 'poly':
            X_val = self.poly.transform(X_val)
        pred = self.model.predict(X_val)[0]
        print(f"Прогноз объема производства: {pred:.1f} ед./мес.")

    def predict_interval(self, start, end, steps=20):
        """Генерация прогноза на заданном интервале значений признака."""
        if self.model is None:
            print("Модель еще не обучена.")
            return None, None

        try:
            X_interval = np.linspace(start, end, steps).reshape(-1, 1)
            y_interval = self.model.predict(self.poly.transform(X_interval)) if self.model_type == 'poly' else self.model.predict(X_interval)

            print(f"\nИнтервальный прогноз по признаку '{self.selected_feature}':")
            print(f"{'Значение признака':<25} | {'Прогноз производства':<20}")
            print("-" * 50)
            for i in range(len(X_interval)):
                print(f"{X_interval[i][0]:<25.1f} | {y_interval[i]:<20.1f}")
            print("-" * 50)

            return X_interval.flatten(), y_interval
        except Exception as e:
            print(f"Ошибка при построении прогноза: {e}")
            return None, None


class OptimizationEngine:
    """Решение транспортной задачи методом линейного программирования (симплекс-метод)."""
    def solve(self, capacities, demands, costs):
        """
        Формирует матрицы ограничений и целевую функцию для scipy.optimize.linprog.
        Ограничения: <= по мощностям источников, == по спросу потребителей.
        """
        if sum(capacities) < sum(demands):
            print("Ошибка: суммарная мощность меньше суммарного спроса. Задача недопустима.")
            return None

        num_sources = len(capacities)
        num_dests = len(demands)
        n_vars = num_sources * num_dests

        # Вектор коэффициентов целевой функции (затраты)
        c = [costs[i][j] for i in range(num_sources) for j in range(num_dests)]

        # Матрица ограничений по мощностям (A_ub * x <= b_ub)
        A_ub = []
        b_ub = []
        for i in range(num_sources):
            row = [0] * n_vars
            for j in range(num_dests):
                row[i * num_dests + j] = 1
            A_ub.append(row)
            b_ub.append(capacities[i])

        # Матрица ограничений по спросу (A_eq * x == b_eq)
        A_eq = []
        b_eq = []
        for j in range(num_dests):
            row = [0] * n_vars
            for i in range(num_sources):
                row[i * num_dests + j] = 1
            A_eq.append(row)
            b_eq.append(demands[j])

        bounds = [(0, None)] * n_vars

        start_time = time.time()
        # Использование современного метода HiGHS для устойчивого решения
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
        exec_time = time.time() - start_time

        if res.success:
            print(f"\nСтатус: УСПЕХ. Время расчета: {exec_time:.4f} сек.")
            print(f"Минимальные затраты: {res.fun:,.2f} тыс. руб.")
            print("\nОптимальный план распределения:")
            idx = 0
            for i in range(num_sources):
                row_vals = []
                for j in range(num_dests):
                    val = float(res.x[idx])
                    row_vals.append(f"{val:6.1f}")
                    idx += 1
                print(f"  Источник {i + 1} (S{i + 1}) -> F1:{row_vals[0]}, F2:{row_vals[1]}, F3:{row_vals[2]}, F4:{row_vals[3]}")
        else:
            print(f"Решение не найдено: {res.message}")
        return res


class Visualizer:
    """Генерация статических графиков высокого разрешения для отчётной документации."""
    @staticmethod
    def plot_radial(samples, calculator):
        """Построение радиальной (паутинной) диаграммы относительных характеристик."""
        if not HAS_MATPLOTLIB or not samples:
            print("Нет данных или библиотека визуализации не установлена.")
            return
        types = list(set(s.product_type for s in samples))
        if len(types) > 1:
            print("\n" + "=" * 50)
            print("ВЫБОР ТИПА ПРОДУКЦИИ ДЛЯ РАДИАЛЬНОЙ ДИАГРАММЫ")
            print("=" * 50)
            for i, p_type in enumerate(types, 1):
                print(f"{i}. {p_type}")
            print("=" * 50)

            while True:
                try:
                    choice = int(input(f"Введите номер типа (1-{len(types)}): "))
                    if 1 <= choice <= len(types):
                        sel = types[choice - 1]
                        break
                    print("Неверный номер. Попробуйте снова.")
                except ValueError:
                    print("Ошибка: введите число.")
        else:
            sel = types[0]
            print(f"\nАвтоматически выбран тип: {sel}")

        type_samples = [s for s in samples if s.product_type == sel]
        if not type_samples:
            print("Нет образцов выбранного типа.")
            return

        all_chars = list(type_samples[0].characteristics.keys())
        angles = np.linspace(0, 2 * np.pi, len(all_chars), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        for i, s in enumerate(type_samples):
            rels = []
            base = calculator.base_values.get(s.product_type, {})
            for ch in all_chars:
                val = s.characteristics.get(ch, {}).get('value', 0)
                b_val = base.get(ch, 1)
                r = b_val / val if (ch in calculator.lower_is_better and val != 0) else (val / b_val if b_val != 0 else 0)
                rels.append(r)
            rels += rels[:1]
            ax.plot(angles, rels, 'o-', linewidth=2, label=s.name)
            ax.fill(angles, rels, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(all_chars)
        ax.set_title(f'Относительные характеристики: {sel}')
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
        plt.tight_layout()
        # Сохранение с разрешением 300 DPI для печати
        plt.savefig('radial_chart.png', dpi=300, bbox_inches='tight')
        plt.show()

    @staticmethod
    def plot_bar(samples):
        """Построение столбчатой диаграммы ранжирования по техническому уровню."""
        if not HAS_MATPLOTLIB or not samples:
            print("Нет данных или библиотека визуализации не установлена.")
            return
        sorted_samples = sorted(samples, key=lambda x: x.technical_level, reverse=True)
        names = [s.name for s in sorted_samples]
        levels = [s.technical_level for s in sorted_samples]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(names, levels, color='steelblue', alpha=0.7)
        for i, v in enumerate(levels):
            ax.text(i, v + 0.02, f"{v:.3f}", ha='center', va='bottom')
        ax.set_ylabel('Технический уровень')
        ax.set_title('Ранжирование продукции по убыванию технического уровня')
        plt.tight_layout()
        plt.savefig('bar_chart.png', dpi=300, bbox_inches='tight')
        plt.show()

    @staticmethod
    def plot_forecast(X, y_true, X_test, y_test, feature_name, model_type, r2):
        """Диаграмма рассеяния с линией регрессии."""
        if not HAS_MATPLOTLIB:
            return
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(X, y_true, color='gray', alpha=0.6, label='Исходные данные')
        ax.plot(X_test, y_test, 'r-', linewidth=2, label=f'{model_type.capitalize()} модель (R2={r2:.3f})')
        ax.set_xlabel(feature_name)
        ax.set_ylabel('monthly_industrial_equipment_production')
        ax.set_title('Зависимость объема производства от выбранного признака')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('forecast_scatter.png', dpi=300, bbox_inches='tight')
        plt.show()

    @staticmethod
    def plot_interval(X, y):
        """Интервальный прогноз динамики показателя."""
        if not HAS_MATPLOTLIB:
            return
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(X, y, 'b-o', markersize=5)
        ax.set_xlabel('Значение признака')
        ax.set_ylabel('Прогноз объема производства')
        ax.set_title('Интервальный прогноз динамики показателя')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('forecast_interval.png', dpi=300, bbox_inches='tight')
        plt.show()


class AppController:
    """Главный контроллер приложения. Управляет навигацией и вызывает методы модулей."""
    def __init__(self):
        self.samples = []
        self.calc = TechLevelCalculator()
        self.data_mgr = DataManager()
        self.forecast = ForecastEngine()
        self.optimizer = OptimizationEngine()
        self.vis = Visualizer()

    def run(self):
        """Основной цикл программы с консольным меню."""
        while True:
            print("\n" + "=" * 60)
            print("ИАС «Производитель промышленного оборудования» (Вариант 15)")
            print("=" * 60)
            print("1. Добавить образец продукции вручную")
            print("2. Загрузить образцы из файла")
            print("3. Показать все образцы")
            print("4. Рассчитать технический уровень")
            print("5. Построить радиальную диаграмму")
            print("6. Построить столбчатую диаграмму")
            print("7. Анализ датасета и выбор модели прогноза")
            print("8. Прогнозирование (интервал)")
            print("9. Оптимизация транспортной задачи")
            print("0. Выход")

            choice = input("\nВыберите действие (0-9): ").strip()

            if choice == '1': self._add_sample()
            elif choice == '2': self._load_samples()
            elif choice == '3': self._show_samples()
            elif choice == '4': self._recalculate_levels()
            elif choice == '5': self.vis.plot_radial(self.samples, self.calc)
            elif choice == '6': self.vis.plot_bar(self.samples)
            elif choice == '7': self._forecast_setup()
            elif choice == '8': self._forecast_interval()
            elif choice == '9': self._run_optimization()
            elif choice == '0':
                # Автосохранение перед выходом
                if self.samples:
                    self.data_mgr.save_to_json(self.samples, 'data_products_saved.json')
                    print("Данные автоматически сохранены.")
                print("Завершение работы...")
                break
            else:
                print("Неверный ввод. Попробуйте снова.")

    def _add_sample(self):
        """Ручной ввод характеристик образца с немедленным расчётом уровня."""
        print("\n--- Добавление образца ---")
        name = input("Название образца: ").strip() or f"Образец_{len(self.samples) + 1}"
        p_type = input("Тип (Промышленные печи / Компрессоры / Прессы): ").strip()
        if p_type not in self.calc.base_values:
            print("Неизвестный тип. Возврат в меню.")
            return
        sample = ProductSample(name, p_type)
        base = self.calc.base_values[p_type]
        weights = self.calc.weights[p_type]
        for ch, b_val in base.items():
            try:
                val = float(input(f"  {ch} [по умолч. {b_val}]: ") or b_val)
                sample.add_characteristic(ch, val, weights.get(ch, 1.0))
            except ValueError:
                print("Ошибка ввода. Пропуск.")
        self.calc.calculate_technical_level(sample)
        self.samples.append(sample)
        print(f"Добавлен: {name}. Тех. уровень: {sample.technical_level}")

    def _load_samples(self):
        """Загрузка ранее сохранённых образцов из JSON."""
        self.samples = self.data_mgr.load_from_json()

    def _show_samples(self):
        """Табличный вывод всех образцов в консоли."""
        if not self.samples:
            print("База пуста.")
            return
        print(f"{'№':<3} {'Название':<20} {'Тип':<25} {'Тех. уровень':<12}")
        print("-" * 65)
        for i, s in enumerate(self.samples, 1):
            print(f"{i:<3} {s.name:<20} {s.product_type:<25} {s.technical_level:<12}")

    def _recalculate_levels(self):
        """Пересчёт уровней для всей базы при изменении справочников."""
        if not self.samples:
            print("База пуста.")
            return
        for s in self.samples:
            self.calc.calculate_technical_level(s)
        print("Пересчет завершен.")

    def _forecast_setup(self):
        """Инициализация прогнозирования: загрузка данных, автовыбор модели, отрисовка графика."""
        if not self.forecast.load_data():
            return
        result = self.forecast.auto_select_model()
        if result:
            X, y, X_test, y_test, r2 = result
            self.vis.plot_forecast(X, y, X_test, y_test,
                                   self.forecast.selected_feature,
                                   self.forecast.model_type, r2)

    def _forecast_interval(self):
        """Запрос границ интервала и построение прогнозного графика."""
        if self.forecast.model is None:
            print("Сначала выполните анализ модели (пункт 7).")
            return

        feat = self.forecast.selected_feature
        mn, mx = self.forecast.df[feat].min(), self.forecast.df[feat].max()
        print(f"\nПризнак: {feat}")
        print(f"Диапазон в данных: [{mn:.1f}, {mx:.1f}]")

        try:
            start = float(input("Начало интервала: "))
            end = float(input("Конец интервала: "))
            steps = int(input("Количество точек: "))

            if start < mn or end > mx:
                print(f"ВНИМАНИЕ: Интервал выходит за пределы данных [{mn:.1f}, {mx:.1f}]")

            X, y = self.forecast.predict_interval(start, end, steps)
            if X is not None and y is not None:
                self.vis.plot_interval(X, y)
        except ValueError:
            print("Ошибка ввода чисел. Проверьте введённые значения.")
        except Exception as e:
            print(f"Произошла ошибка: {e}")

    def _run_optimization(self):
        """
        Интерактивный ввод параметров транспортной задачи.
        По умолчанию подставляются значения из задания для Варианта 15.
        """
        print("\n" + "=" * 60)
        print("ТРАНСПОРТНАЯ ЗАДАЧА (Вариант 15)")
        print("=" * 60)
        print("Введите исходные данные (нажмите Enter для использования значений по умолчанию):")

        caps_input = input("Мощности источников S1,S2,S3 (через пробел) [100 80 70]: ").strip()
        caps = list(map(float, caps_input.split())) if caps_input else [100.0, 80.0, 70.0]

        dems_input = input("Спрос потребителей F1,F2,F3,F4 (через пробел) [60 70 80 40]: ").strip()
        dems = list(map(float, dems_input.split())) if dems_input else [60.0, 70.0, 80.0, 40.0]

        print("\nВведите матрицу затрат (по строкам, через пробел):")
        costs = []
        defaults = [[800, 850, 900, 950], [880, 820, 870, 920], [960, 910, 840, 890]]
        for i in range(3):
            row_in = input(f"  S{i + 1} (по умолч. {defaults[i]}): ").strip()
            costs.append(list(map(float, row_in.split())) if row_in else defaults[i])

        input("\nНажмите Enter для расчета оптимального плана...")
        self.optimizer.solve(caps, dems, costs)


if __name__ == "__main__":
    app = AppController()
    app.run()