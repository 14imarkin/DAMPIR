class Bootstrap:
    """
    Реализация алгоритма Бутстреп для искусственного увеличения
    числа примеров в датасете.
    """
    # --- Инициализация ---
    def __init__(self, N, M, generator):
        self.N = N                  # размер изначальной выборки
        self.M = M                  # размер бутстреп выборки
        self.generator = generator  # генератор ПСЧ для формирования выборки

    # --- бизнес-логика ---
    def make_sample(self):
        """
        Генерация бутстреп выборки индексов.
        """
        result = []
        for _ in range(self.M):
            result.append(self.generator.randint(self.N))
        return result