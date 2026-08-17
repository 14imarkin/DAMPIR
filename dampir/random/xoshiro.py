class Xoshiro:
    """
    Генератор псевдослучайных чисел XorShiftRotate256**, являющийся стандартом
    в Data Science.
    """
    def __init__(self, init_state):
        self.init_state = init_state    # Массив затравки генератора
        self.mask = 0xFFFFFFFFFFFFFFFF  # Из-за особенностей битовых операций в Python необходима маска для фиксации длины чисел
        self.S0 = init_state[0]
        self.S1 = init_state[1]
        self.S2 = init_state[2]
        self.S3 = init_state[3]
  
    def star_star(self, value, bias):
        """
        Основная операция, порождающая псевдослучайность.
        """
        result = ((value << bias) | (value >> (64 - bias))) & self.mask
        return result
  
    def next(self):
        """
        Алгоритм генерации следующего числа.
        """
        # Новое случайное число
        result = (self.star_star((self.S1 * 5) & self.mask, 7) * 9) & self.mask
        # Временная переменная для обновления
        temp = (self.S1 << 17) & self.mask
        # Линейный шаг обновления
        self.S2 = self.S2 ^ self.S0
        self.S3 = self.S3 ^ self.S1
        self.S1 = self.S1 ^ self.S2
        self.S0 = self.S0 ^ self.S3
        self.S2 = self.S2 ^ temp
        self.S3 = self.star_star(self.S3, 45)
        return result
  
    def randint(self, n):
        """
        Генерация псевдослучайного целого числа от 0 до n-1 включительно.
        """
        limit = self.mask - (self.mask % n)   # Необходимо для равномерного распределения результатов
        while True:
            result = self.next()
            if result < limit:
                return result % n

S0 = 0xddc4b31a8964724b
S1 = 0xb454d4ff7db5ef79
S2 = 0x486440db79d84931
S3 = 0x6e9fec0bcfa43831
init_state = [S0, S1, S2, S3]
generator = Xoshiro(init_state)

result = []
N = 1000000
for i in range(N):
  result.append(generator.randint(5))

print(f"0: ", round(result.count(0) / N * 100, 1))
print(f"1: ", round(result.count(1) / N * 100, 1))
print(f"2: ", round(result.count(2) / N * 100, 1))
print(f"3: ", round(result.count(3) / N * 100, 1))
print(f"4: ", round(result.count(4) / N * 100, 1))