import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_metrics(csv_path='results/metrics.csv', output_dir='results'):
    if not os.path.exists(csv_path):
        print(f"Помилка: Файл {csv_path} не знайдено.")
        return

    # Завантаження даних
    df = pd.read_csv(csv_path)
    
    # Налаштування стилю
    plt.style.use('seaborn-v0_8-muted')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    # Графік Точності (Accuracy)
    ax1.plot(df['Round'], df['Accuracy'], marker='o', color='green', linewidth=2, label='Global Accuracy')
    ax1.set_title('Прогрес точності федеративного навчання', fontsize=14)
    ax1.set_xlabel('Раунд', fontsize=12)
    ax1.set_ylabel('Точність (%)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()

    # Графік Втрат (Loss)
    ax2.plot(df['Round'], df['Loss'], marker='s', color='red', linewidth=2, label='Global Loss')
    ax2.set_title('Прогрес втрат федеративного навчання', fontsize=14)
    ax2.set_xlabel('Раунд', fontsize=12)
    ax2.set_ylabel('Втрати', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()

    plt.tight_layout()
    
    # Збереження графіку
    plot_path = os.path.join(output_dir, 'training_plot.png')
    plt.savefig(plot_path)
    print(f"Графіки збережено у: {plot_path}")
    
    # Спробуємо показати вікно, якщо це можливо в оточенні користувача
    try:
        plt.show()
    except:
        pass

if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    plot_metrics()
