import argparse
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

def generate_synthetic_iot_data(n_samples=10000):
    """
    Генерує синтетичний набір даних, що імітує показники IoT-сенсорів для задачі бінарної класифікації.
    """
    print("Генерація синтетичного набору даних...")
    X, y = make_classification(
        n_samples=n_samples,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=42,
        weights=[0.8, 0.2] # Імітація дисбалансу класів (наприклад, аномалії складають 20%)
    )
    
    # Створення DataFrame з назвами колонок-сенсорів
    columns = ['Temperature', 'Humidity', 'Pressure', 'Vibration', 'Light']
    df = pd.DataFrame(X, columns=columns)
    df['Label'] = y
    
    # Штучне додавання NaN для демонстрації етапу очищення даних
    np.random.seed(42)
    for col in columns:
        mask = np.random.rand(len(df)) < 0.05 # 5% пропущених значень у кожній колонці
        df.loc[mask, col] = np.nan
        
    return df

def main():
    parser = argparse.ArgumentParser(description="Підготовка IoT-датасету для симуляції розподіленого навчання Federated Learning.")
    parser.add_argument('--nodes', type=int, required=True, help="Кількість клієнтських IoT-вузлів (де 'N' - кількість шардів)")
    parser.add_argument('--samples', type=int, default=10000, help="Загальна кількість зразків для генерації датасету")
    parser.add_argument('--output_dir', type=str, default='data/', help="Директорія для збереження файлів шардів")
    args = parser.parse_args()

    N = args.nodes
    output_dir = args.output_dir

    # 1. Завантаження (або генерація) датасету
    df = generate_synthetic_iot_data(n_samples=args.samples)
    print(f"Початковий розмір датасету: {df.shape}")

    # 2. Очищення даних (видалення NaN)
    print("1) Очищення даних: видалення пропущених значень (NaN)...")
    df_cleaned = df.dropna().reset_index(drop=True)
    print(f"Розмір після очищення: {df_cleaned.shape}")

    # 3. Нормалізація (StandardScaler)
    print("2) Нормалізація даних: використання StandardScaler...")
    scaler = StandardScaler()
    
    # Виділяємо ознаки (показники сенсорів) та мітку (цільову змінну)
    feature_cols = df_cleaned.columns[:-1]
    label_col = df_cleaned.columns[-1]
    
    X = df_cleaned[feature_cols]
    y = df_cleaned[label_col]
    
    X_scaled = scaler.fit_transform(X)
    df_normalized = pd.DataFrame(X_scaled, columns=feature_cols)
    df_normalized[label_col] = y

    # 4. Рівномірний розподіл на N незалежних шардів
    print(f"3) Рівномірний розподіл на {N} незалежних шардів...")
    # Перемішування даних перед розподілом, щоб кожен вузол отримав репрезентативну вибірку
    df_shuffled = df_normalized.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Розрахунок базового розміру одного шарду
    chunk_size = len(df_shuffled) // N
    
    # Створення вихідної директорії, якщо вона не існує
    # Якщо output_dir містить відносний або абсолютний шлях
    full_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_dir)
    os.makedirs(full_output_dir, exist_ok=True)

    # 5. Збереження у вигляді окремих CSV-файлів у папку 'data/'
    print(f"4) Збереження даних у директорію: {full_output_dir}")
    for i in range(N):
        start_idx = i * chunk_size
        # Останній шард забирає можливий залишок даних (якщо не ділиться націло)
        end_idx = (i + 1) * chunk_size if i < N - 1 else len(df_shuffled)
        
        chunk = df_shuffled.iloc[start_idx:end_idx]
        output_file = os.path.join(full_output_dir, f'node_{i+1}.csv')
        chunk.to_csv(output_file, index=False)
        print(f" - Збережено шард {i+1} ({len(chunk)} зразків) у файл {f'node_{i+1}.csv'}")

    print("\nПідготовка датасету завершена успішно!")

if __name__ == "__main__":
    main()
