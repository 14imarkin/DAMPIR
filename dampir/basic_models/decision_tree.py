# TODO: мажоритарный класс в листе

# Ivan P. Markin, 2026
# Реализация решающего дерева для решения задач бинарной классификации на чистом Python. 

# ===============
# --- Импорты ---
# ===============
import random

# =======================================
# --- Компоненты для структуры дерева ---
# =======================================
class Node:
    """
    Класс узла дерева, содержащий свою фичу feature и еë наилучший порог threshold, 
    минимизирующий критерий джини. Ссылается на дочерние узлы (left и right) для 
    создания рекурсивной структуры. Расположен на глубине depth в дереве.
    """
    def __init__(self, feature, threshold, left, right, depth=0):
        self.feature = feature         # Признак для разбиения
        self.threshold = threshold     # Порог признака
        self.left = left               # Левый дочерний узел
        self.right = right             # Правый дочерний узел
        self.depth = depth             # Глубина узла
  
class Leaf:
    """
    Класс листа дерева, содержащий конечное предсказание класса value и свою глубину 
    depth. Является "концом" дерева и замыкает рекурсию.
    """
    def __init__(self, value, depth):
        self.value = value             # Предсказание класса
        self.depth = depth             # Глубина узла

# ==============
# --- Дерево ---
# ==============
class DecisionTree:
    """
    Модель решающего дерева для решения задач бинарной классификации, построенная на 
    объектах X и метках y = {0, 1}. Обучение выполняется методом минимизации критерия 
    Джини. Предусмотрена реализация бэггинга и Random Forest.
    max_depth — максимальная глубина дерева
    min_samples — минимальное число примеров для построения узла, иначе строится лит.
    """
    # --- Инициализация ---
    def __init__(self, X, y, max_depth, min_samples):
        self.X = X                                      # Объекты обучающей выборки
        self.y = y                                      # Ответы обучающей выборки
        self.n = len(X[0])                              # Число признаков
        self.L = len(X)                                 # Число примеров
        self.max_depth = max_depth                      # Максимальная глубина
        self.min_samples = min_samples                  # Минимальное число примеров
        self.node_features = max(1, int(self.n ** 0.5)) # Число признаков, по которым строятся узлы (Random Forest)
        
    # --- Реализация разбиения ---
    def make_feature_idxs_subset(self):
        """
        Метод, выводящий подвыборку индексов признаков. Каждый узел получает 
        свой набор признаков для реализации Random Forest.
        """
        result = [i for i in range(self.n)]
        random.shuffle(result)
        result = result[:self.node_features]
        return result
 
    def make_thresholds(self, feature_idx, current_X_idxs):
        """
        Метод, получающий индекс рассматриваемой фичи feature_idx и текущую подвыборку 
        индексов датасета current_X_idxs, выдающий массив пороговых значений этой фичи, 
        которые нужно перебрать при построении узла. 
        """
        # –- Построение отсортированного массива уникальных значений фичи –- 
        feature_values = []
        for i in current_X_idxs:
            new_value = self.X[i][feature_idx]
            feature_values.append(new_value)
        feature_values = list(set(sorted(feature_values)))
        # –- Расчет пороговых значений --
        thresholds = []
        for i in range(len(feature_values)-1):
            threshold = (feature_values[i+1] + feature_values[i]) / 2
            thresholds.append(threshold)
        return thresholds
  
    def gini(self, current_X_idxs):
        """
        Метод,принимающий индексы текущей подвыборки датасета current_X_idxs, 
        выдающий подсчитанное на этих данных значение критерия Джини.
        """
        if not current_X_idxs:
            return 0.
        p0 = len([x_idx for x_idx in current_X_idxs if self.y[x_idx] == 0]) / len(current_X_idxs)
        p1 = len([x_idx for x_idx in current_X_idxs if self.y[x_idx] == 1]) / len(current_X_idxs)
        result = 1 - p0 ** 2 - p1 ** 2
        return result
    
    def find_best_split(self, current_X_idxs, current_features_idxs):
        """
        Метод, находящий лучшее разбиение ткущего узла два дочерних, основывясь
        на минимизации критерия Джини по текущим индексам данных current_X_idxs
        и признаков current_features_idxs.
        """
        # -- Подготовка к циклу --
        g_root = self.gini(current_X_idxs)  # Критерий Джини родителя
        best_feature_idx = 0
        best_threshold = 0.5
        best_gini_gain = -1.
        # -- Цикл --
        # Поиск лучшей фичи для разбиения
        for feature_idx in current_features_idxs:
            # Поиск лучшего порога для разбиения
            for threshold in self.make_thresholds(feature_idx, current_X_idxs):
                # Разбиение на два дочерних листа
                left_X_idxs, right_X_idxs = [], []
                for i in current_X_idxs:
                    if self.X[i][feature_idx] < threshold:
                        left_X_idxs.append(i)
                    else:
                        right_X_idxs.append(i)
                # Подсчет критерия Джини текущего разбиения
                g_left = self.gini(left_X_idxs)
                g_right = self.gini(right_X_idxs)
                g_split = len(left_X_idxs) * g_left / len(current_X_idxs) + len(right_X_idxs) * g_right / len(current_X_idxs)
                g_gain = g_root - g_split
                # Если оказалось лучше, обновляем
                if g_gain > best_gini_gain:
                    best_feature_idx = feature_idx
                    best_threshold = threshold
                    best_gini_gain = g_gain
        return best_feature_idx, best_threshold,best_gini_gain

    # --- Реализация построения дерева ---
    def stop_criteria(self, current_X_idxs, depth):
        """
        Сводный критерий остановки построения решающего дерева, состоящий из ограничения 
        глубины, ограничения на минимальную выборку данных для разбиения и проверки на, 
        что в узле остались примеры одного класса.
        """
        # –- Проверка глубины --
        if depth == self.max_depth:
            return True
        # –- Проверка возможности разбиения --
        if len(current_X_idxs) < self.min_samples:
            return True
        # –- Проверка, что все примеры класса 0 --
        flag = False
        for i in current_X_idxs:
            if self.y[i] == 0:
                continue
            else:
                flag = True
                break
        # –- Проверка, что все примеры класса 1 --
        if flag == False:
            return True
        flag = False
        for i in current_X_idxs:
            if self.y[i] == 1:
                continue
            else:
                flag = True
                break
        if flag == False:
            return True
        # Если ни одного условия не выполнено, то продолжаем строить дерево
        else:
            return False

    def _build_tree(self, current_X_idxs, depth):
        """
        Шаг рекурентного построения дерева.
        """
        # Проверка критерия остановки
        if self.stop_criteria(current_X_idxs, depth):
            return Leaf(self.y[current_X_idxs[0]], depth)
        # Выбор подвыборки признаков
        current_feature_idx = self.make_feature_idxs_subset()
        # Нахождение лучшего разбиения
        best_feature, best_threshold, best_gain = self.find_best_split(current_X_idxs, current_feature_idx)
        # Если не улучшилось, то это лист
        if best_gain <= 0:
            return Leaf(self.y[current_X_idxs[0]], depth)
        # Разбиение на дочерние ветви
        left_idxs = [i for i in current_X_idxs if self.X[i][best_feature] < best_threshold]
        right_idxs = [i for i in current_X_idxs if self.X[i][best_feature] >= best_threshold]
        # Если пустые, то это лист
        if not left_idxs or not right_idxs:
            return Leaf(self.y[current_X_idxs[0]], depth)
        # Построение новых ветвей
        left_subtree = self._build_tree(left_idxs, depth + 1)
        right_subtree = self._build_tree(right_idxs, depth + 1)
        return Node(best_feature, best_threshold, left_subtree, right_subtree, depth)
  
    def fit(self):
        """ 
        Построение дерева.
        """
        all_idxs = list(range(self.L))
        self.root = self._build_tree(all_idxs, depth=0)
        return self

    # --- Прямой проход дерева ---
    def predict(self, x):
        """
        Предсказание дерева.
        """
        node = self.root
        while isinstance(node, Node):
            if x[node.feature] < node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value
     
# --- Пример использования ---
#X = [[1, 0, 1], 
#     [1, 2, 0], 
#     [2, 2, 1]]  
#y = [1, 1, 0] 
#model = DecisionTree(X, y, 3, 1)
#model.fit()
#print(model.predict([1, 0, 1]))