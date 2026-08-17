def sign(x: float) -> float:
    """
    Функция sign(x), производная от функции abs(x), доопределен
    ная нулем в нуле.
    """
    if x > 0:
        return 1
    if x == 0:
        return 0
    if x < 0:
        return -1
    
def fact(n: int) -> int:
    """
    Возвращает факториал числа n.
    """
    result = 1
    for i in range(1, n+1):
        result *= i
    return result
 
def exp(x: float, eps=1e-8) -> float:
    """
    Возвращает result = e^x с погрешностью не более eps. Расчет реализован на основе ряда Тейлора.
    """
    n = 0
    result = 0
    prev_result = 100
    while abs(result - prev_result) > eps:
        prev_result = result
        result += x ** n / fact(n)
        n += 1
    return result