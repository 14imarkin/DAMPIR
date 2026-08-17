import pytest

# --- Тестирование линейной регрессии ---
from dampir.basic_models.linear_regression import LinearRegression as DamLinearRegression
from sklearn.linear_model import LinearRegression as SklLinearRegression

def test_linear_regression():
    """
    Сравнение алгоритма построения линейной регрессии c алгоритмом из 
    библиотеки scikit-learn.
    """
    # Обучающая выборка
    X_train = [[0, 0], [1, 1], [2, 2]]
    y_train = [0, 1, 2]
    # Построение модели dampir
    model1 = DamLinearRegression(X_train, y_train, epochs=2000, lr=0.01, alpha=0, beta=0)
    model1.fit()
    # Построение модели sklearn
    model2 = SklLinearRegression()
    model2.fit(X_train, y_train)
    # Тестовая выборка
    X_test1 = [1.5, 1.5]
    X_test2 = [[1.5, 1.5]]
    # Предсказание
    pred1 = model1.predict(X_test1)
    pred2 = model2.predict(X_test2)[0]
    assert pred1 == pytest.approx(pred2, abs=1e-1)

# --- Тестирование логистической регрессии ---
from dampir.basic_models.logistic_regression import LogisticRegression as DamLogisticRegression
from sklearn.linear_model import LogisticRegression as SklLogisticRegression

def test_or():
    """
    Проверка корректности аппроксимации логического "или".
    """
    # Обучающая выборка
    X = [[-2], [-1], [1], [2]]
    y = [0, 0, 1, 1]
    # Построение модели
    model = DamLogisticRegression(X, y, threshold=0.5, epochs=2000, lr=0.1, alpha=0, beta=0)
    model.fit()
    # Проверка полученных предсказаний с метками
    preds = [model.predict_class(x) for x in X]
    assert preds == y

def test_and():
    """
    Проверка корректности аппроксимации логического "и".
    """
    # Обучающая выборка
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 0, 0, 1]
    # Построение модели
    model = DamLogisticRegression(X, y, threshold=0.5, epochs=5000, lr=0.3, alpha=0, beta=0)
    model.fit()
    # Проверка полученных предсказаний с метками
    preds = [model.predict_class(x) for x in X]
    assert preds == y

def test_real():
    """
    Сравнение алгоритма построения логистической регрессии c алгоритмом из 
    библиотеки scikit-learn.
    """
    # Обучающая выборка
    X_train = [[1.50, 0.50], [1.55, 0.60], [1.60, 0.55], [1.65, 0.70],
              [1.75, 0.65], [1.80, 0.80], [1.85, 0.75], [1.90, 0.90]]
    y_train = [0, 0, 0, 0, 1, 1, 1, 1]
    # Построение модели dampir
    model1 = DamLogisticRegression(X_train, y_train, threshold=0.5, epochs=100000, lr=0.001, alpha=0, beta=0)
    model1.fit()
    # Построение модели sklearn
    model2 = SklLogisticRegression(max_iter=1000)
    model2.fit(X_train, y_train)
    # Тестовая выборка
    X_test = [[1.72, 0.68], [1.62, 0.58], [1.80, 0.85], [1.55, 0.52]]
    # Сравнение 
    preds1 = [model1.predict_class(x) for x in X_test]
    preds2 = list(model2.predict(X_test))
    assert preds1 == preds2