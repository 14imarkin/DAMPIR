import copy
from dampir.math_utils.func import sign
from dampir.math_utils.linalg import dot

class LinearRegression:
    """
    Модель линейной регрессии по данным x и целевой переменной y, реализуемая при помощи
    градиентного спуска c гиперпараметрами epochs и learning rate. Реализованы регуляри-
    зация L1 и L2.
    """
    # --- Инициализация ---
    def __init__(self, x, y, epochs=1000, lr=0.01, alpha=0, beta=0):
        # Аппроксимируемые данные
        self.x = x             # объекты
        self.y = y             # ответы
        # Инициализация весов
        self.n = len(x[0])     # число признаков
        self.L = len(x)        # число примеров
        self.w = [0] * self.n  # веса
        self.b = 0             # сдвиги
        # Гиперпараметры ГС
        self.epochs = epochs   # число шагов ГС
        self.lr = lr           # learning rate
        # Параметры регуляризации
        self.alpha = alpha     # L2
        self.beta = beta       # L1
 
    # --- Реализация ГС --- 
    def predict(self, x):
        """
        Расчет предсказания result целевой переменной на основе входного объекта x.
        """
        result = dot(self.w, x) + self.b
        return result
  
    def gradient_descent_step(self):
        """
        Шаг градиентного спуска, обновляющий веса w и сдвиг b. Градиент считается
        на всëм датасете.
        """
        # -- Обновление w --
        # Копирование массива весов
        w_new = copy.deepcopy(self.w)
        # Проход по каждому весу, отвечающему одному признаку
        for i in range(self.n):
            grad = 0
            # Проход по объектам датасета
            for l in range(self.L):
                grad += self.x[l][i] * (self.y[l] - self.predict(self.x[l]))
        grad *= (-2) / self.L
        w_new[i] = self.w[i] - self.lr * (grad + self.alpha * self.w[i] + self.beta * sign(self.w[i]))
        self.w = w_new
        # -- Обновление b --
        grad = 0
        b_new = self.b
        for l in range(self.L):
            grad += self.y[l] - self.predict(self.x[l])
        grad *= (-2) / self.L
        b_new = self.b - self.lr * grad
        self.b = b_new
  
    # --- Построение модели и прямой проход --- 
    def fit(self):
        """
        Построение модели.
        """
        for epoch in range(self.epochs):
            self.gradient_descent_step()

# --- Пример линейной регрессии ---    
# data = [[0, 0], [1, 1], [2, 2]]
# labels = [0, 1, 2]
# model = LinearRegression(data, labels, 1000, 0.01,0.00, 0.0)
# model.fit()
# print(model.w, model.b)