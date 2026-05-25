import pandas as pd
import os

def create_poisoned_data(input_csv='data/node_3.csv', output_csv='data/node_3_malicious.csv'):
    if not os.path.exists(input_csv):
        print(f"Помилка: Файл {input_csv} не знайдено.")
        return

    # Завантаження даних
    df = pd.read_csv(input_csv)
    
    print(f"--- Створення отруєних даних (Label Flipping Attack) ---")
    print(f"Початковий розподіл міток:\n{df['Label'].value_counts()}")

    # Інвертування міток (0 -> 1, 1 -> 0)
    # Це класична атака, яка збиває модель з пантелику
    df['Label'] = 1 - df['Label']

    print(f"Новий розподіл міток (після інверсії):\n{df['Label'].value_counts()}")

    # Збереження
    df.to_csv(output_csv, index=False)
    print(f"Отруєні дані збережено у: {output_csv}")

if __name__ == "__main__":
    create_poisoned_data()
