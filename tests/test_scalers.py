import pytest

# --- Тестирование МинМакс скейлера ---
from dampir.data_utils.scalers import MinMaxScaler

def test_minmax_scaler():
    """
    Проверка на то, что применение обратного преобразования к
    нормализованным данным приводит их к исходному виду.
    """
    data = [0, 1, 2, 3, 4, 5]  
    scaler = MinMaxScaler()
    scaler.transform(data)
    scaler.inverse_transform(data)
    assert data == [0, 1, 2, 3, 4, 5]

# --- Тестирование стандарт скейлера ---
from dampir.data_utils.scalers import StdScaler
def test_minmax_scaler():
    """
    Проверка на то, что применение обратного преобразования к
    нормализованным данным приводит их к исходному виду.
    """
    data = [0, 1, 2, 3, 4, 5]  
    scaler = StdScaler()
    scaler.transform(data)
    scaler.inverse_transform(data)
    assert data == [0, 1, 2, 3, 4, 5]
