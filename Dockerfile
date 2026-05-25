# Використовуємо полегшений офіційний образ Python
FROM python:3.9-slim

# Робоча директорія всередині віртуального контейнера
WORKDIR /app

# Оновлення пакетів ОС та встановлення базових інструментів компіляції (для psutil/NumPy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Копіюємо список залежностей
COPY requirements.txt .

# Встановлюємо залежності без використання кешу для зменшення ваги образу
RUN pip install --no-cache-dir -r requirements.txt

# Копіюємо всі файли нашого ML-проєкту у контейнер
COPY . .

# Команда заглушка (основні команди передаватимуться через docker-compose)
CMD ["python", "--version"]
