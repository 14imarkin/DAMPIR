# TODO: data_utils.statisctics, robust_scaler

class MinMaxScaler:
    """
    Реализация алгоритма нормализации данных MinMaxScaler, методы ко-
    торого принимают массив данных data (например, значения i-го приз-
    нака каждого примера из датасета).
    """
    def transform(self, data):
        """
        Преобразование данных в нормализованный вид.
        """
        self.min = min(data)
        self.range = max(data) - self.min
        for i in range(len(data)):
            data[i] = (data[i] - self.min) / self.range  
        return data
  
    def inverse_transform(self, data):
        """
        Обратное преобразование данных в исходное представление.
        """
        for i in range(len(data)):
            data[i] = data[i] * self.range + self.min
        return data

class StdScaler:
    """
    Реализация алгоритма нормализации данных Standart Scaler, методы ко-
    торого принимают массив данных data (например, значения i-го приз-
    нака каждого примера из датасета).
    """
    def transform(self, data):
        """
        Преобразование данных в нормализованный вид.
        """
        self.mean = sum(data) / len(data)
        self.std = (sum([(x - self.mean)**2 for x in data]) / len(data))**0.5
        for i in range(len(data)):
            data[i] = (data[i] - self.mean) / self.std  
        return data
  
    def inverse_transform(self, data):
        """
        Обратное преобразование данных в исходное представление.
        """
        for i in range(len(data)):
            data[i] = data[i] * self.std + self.mean
        return data 
