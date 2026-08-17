# TODO: MinMaxScaler; One-Hot Encoder;
#       Metrics: Precision, Recall, ROC-AUC, 
#                beta, f1, etc.

import copy
from dampir.math_utils.func import sign, exp, fact
from dampir.math_utils.linalg import dot

class LogisticRegression:
    """
    Модель логистической регрессии по данным x и 
    целевой переменной y, реализуемая при
    помощи градиентного спуска с гиперпараметрами
    epochs и learning rate. Реализованы регуляри
    зация L1 и L2.
    """
    # --- Инициализация ---
    def __init__(self, X, y, threshold, epochs, lr, alpha, beta):
        # Аппроксимируемые данные
        self.X = X
        self.y = y
        # Пороговое значение
        self.threshold = threshold
        # Инициализация весов
        self.n = len(X[0])
        self.L = len(X)
        self.w = [0] * self.n
        self.b = 0
        # Гиперпараметры ГС
        self.epochs = epochs
        self.lr = lr
        # Параметры регуляризации
        self.alpha = alpha
        self.beta = beta
 
    # --- Предсказания ---
    def predict_score(self, x):
        """
        Расчет предсказания скора на основе входного объекта x.
        """
        result = 1 / (1 + exp((-1) * (dot(self.w, x) + self.b)))
        return result
  
    def predict_class(self, x):
        """
        Расчет предсказания класса на основе входного объекта x.
        """
        y = self.predict_score(x)
        if y >= self.threshold:
            return 1
        else:
            return 0
   
    # --- Реализация ГС ---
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
                grad += self.X[l][i] * (self.y[l] - self.predict_score(self.X[l]))
            grad *= (-1) / self.L
            w_new[i] = self.w[i] - self.lr * (grad + self.alpha * self.w[i] + self.beta * sign(self.w[i]))
        self.w = w_new
        # -- Обновление b --
        grad = 0
        b_new = self.b
        for l in range(self.L):
            grad += self.y[l] - self.predict_score(self.X[l])
        grad *= (-1) / self.L
        b_new = self.b - self.lr * grad
        self.b = b_new
  
    def fit(self):
        """
        Построение модели.
        """
        for epoch in range(self.epochs):
            self.gradient_descent_step()