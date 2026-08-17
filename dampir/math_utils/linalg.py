def dot(x: list, y: list) -> float:
    """
    Скалярное произведение векторов x и y.
    """
    # --- Исключения ---
    if len(x) != len(y):
        raise ValueError(f"Размерности векторов не совпадают: len(x)={len(x)}, len(y)={len(y)}")
    # --- Бизнес-логика ---
    result = 0
    for i in range(len(x)):
            result += x[i] * y[i]
    return result