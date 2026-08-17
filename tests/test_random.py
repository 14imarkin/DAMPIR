import pytest

# --- Тестирование генератора Xoshiro ---
from dampir.random.xoshiro import Xoshiro 

def test_xoshiro():
    """
    Проверка на равномерность распределения результатов, выдаваемых
    алгоритмом.
    """
    # Генерация затравки
    S0 = 0xddc4b31a8964724b
    S1 = 0xb454d4ff7db5ef79
    S2 = 0x486440db79d84931
    S3 = 0x6e9fec0bcfa43831
    init_state = [S0, S1, S2, S3]
    # Создание генератора
    generator = Xoshiro(init_state)
    # Генерация последовательности псевдослучайных чисел
    result = []
    N = 1000000
    for i in range(N):
        result.append(generator.randint(5))
    # Подсчет результатов
    count_0 = round(result.count(0) / N * 100, 1)
    count_1 = round(result.count(1) / N * 100, 1)
    count_2 = round(result.count(2) / N * 100, 1)
    count_3 = round(result.count(3) / N * 100, 1)
    count_4 = round(result.count(4) / N * 100, 1)
    # Условие корректности
    pred = [count_0, count_1, count_2, count_3, count_4,]
    ans = [20, 20, 20, 20, 20]
    assert ans == pytest.approx(pred, abs=1)