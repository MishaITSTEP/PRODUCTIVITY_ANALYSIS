import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def parse_directories(base_path='./'):
    """Знаходить усі папки з результатами експериментів (наприклад, results_2_nodes)."""
    dir_pattern = re.compile(r'results_(\d+)_nodes')
    results_dirs = []
    
    for entry in os.listdir(base_path):
        if os.path.isdir(os.path.join(base_path, entry)):
            match = dir_pattern.match(entry)
            if match:
                results_dirs.append((int(match.group(1)), entry))
                
    # Сортуємо папки за кількістю вузлів (зростання)
    return sorted(results_dirs, key=lambda x: x[0])

def main():
    print("--- Запуск Аналізу та Візуалізації Метрик ---")
    directories = parse_directories()
    
    if not directories:
        print("Не знайдено жодної директорії з результатами (results_*_nodes).")
        print("Спочатку запустіть експерименти через run_experiment.py, наприклад: python run_experiment.py --nodes 3")
        return

    # Списки для агрегації даних
    scalability_data = []
    workload_data = []
    accuracy_data = []

    for n_nodes, dir_name in directories:
        print(f"Обробка даних з: {dir_name}...")
        
        # 1. Читання серверних метрик (для середньої затримки раунду)
        server_csv = os.path.join(dir_name, "metrics_server.csv")
        if os.path.exists(server_csv):
            df_server = pd.read_csv(server_csv)
            # Обчислення середньої затримки обробки на один раунд
            avg_latency = df_server['round_latency_sec'].mean()
            scalability_data.append({
                'Nodes': n_nodes, 
                'Average Round Latency (sec)': avg_latency
            })
            
        # 2. Читання клієнтських метрик (для CPU/RAM)
        for i in range(1, n_nodes + 1):
            client_csv = os.path.join(dir_name, f"metrics_node_{i}.csv")
            if os.path.exists(client_csv):
                try:
                    df_client = pd.read_csv(client_csv)
                    for _, row in df_client.iterrows():
                        workload_data.append({
                            'Nodes': n_nodes,
                            'Client ID': i,
                            'CPU Usage (%)': row['cpu_usage_percent'],
                            'RAM Usage (MB)': row['ram_usage_mb']
                        })
                except Exception as e:
                    print(f"Помилка читання {client_csv}: {e}")

        # 3. Читання метрик точності (з global history)
        metrics_csv = os.path.join(dir_name, "metrics.csv")
        if os.path.exists(metrics_csv):
            df_metrics = pd.read_csv(metrics_csv)
            for _, row in df_metrics.iterrows():
                accuracy_data.append({
                    'Nodes': n_nodes,
                    'Round': int(row['Round']),
                    'Accuracy': row['Accuracy']
                })

    # Перетворення у pandas DataFrames
    df_scalability = pd.DataFrame(scalability_data)
    df_workload = pd.DataFrame(workload_data)
    df_accuracy = pd.DataFrame(accuracy_data)

    # Створення директорії для готових графіків
    os.makedirs('analysis_plots', exist_ok=True)
    
    # Налаштування красивого стилю для Seaborn
    sns.set_theme(style="whitegrid", context="talk")

    # =========================================================
    # Графік 1: Масштабованість (Scalability / Latency)
    # =========================================================
    if not df_scalability.empty:
        plt.figure(figsize=(10, 6))
        sns.lineplot(
            data=df_scalability, 
            x='Nodes', 
            y='Average Round Latency (sec)', 
            marker='o', 
            markersize=10, 
            linewidth=3,
            color='#d9534f'
        )
        plt.title('Графік масштабованості: Середня затримка раунду від кількості вузлів', pad=15)
        plt.xlabel('Кількість клієнтських вузлів (N)')
        plt.ylabel('Середній час раунду (секунди)')
        plt.xticks(df_scalability['Nodes'].unique())
        plt.tight_layout()
        plt.savefig('analysis_plots/1_scalability_plot.png', dpi=300)
        plt.close()
        print(" - Збережено: analysis_plots/1_scalability_plot.png")

    # =========================================================
    # Графік 2: Навантаження клієнта (Boxplot для CPU та RAM)
    # =========================================================
    if not df_workload.empty:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Візуалізація розкиду CPU Usage
        sns.boxplot(
            data=df_workload, 
            x='Nodes', 
            y='CPU Usage (%)', 
            ax=axes[0], 
            palette="Blues"
        )
        axes[0].set_title('Споживання процесора (CPU) під час навчання')
        axes[0].set_xlabel('Сценарій (N вузлів)')
        axes[0].set_ylabel('CPU Usage (%)')
        
        # Візуалізація розкиду RAM Usage
        sns.boxplot(
            data=df_workload, 
            x='Nodes', 
            y='RAM Usage (MB)', 
            ax=axes[1], 
            palette="Greens"
        )
        axes[1].set_title('Споживання пам\'яті (RAM) під час навчання')
        axes[1].set_xlabel('Сценарій (N вузлів)')
        axes[1].set_ylabel('RAM Usage (MB)')

        plt.suptitle('Глобальний моніторинг ресурсів на Edge-вузлах (Boxplot)', y=1.02)
        plt.tight_layout()
        plt.savefig('analysis_plots/2_client_workload_boxplot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(" - Збережено: analysis_plots/2_client_workload_boxplot.png")

    # =========================================================
    # Графік 3: Точність моделі (Accuracy vs Rounds)
    # =========================================================
    if not df_accuracy.empty:
        plt.figure(figsize=(10, 6))
        # Малюємо лінії точності для кожного експерименту N
        sns.lineplot(
            data=df_accuracy, 
            x='Round', 
            y='Accuracy', 
            hue='Nodes', 
            marker='s', 
            markersize=8,
            linewidth=2.5, 
            palette="deep"
        )
        plt.title('Конвергенція точності (Accuracy) моделі', pad=15)
        plt.xlabel('Номер раунду (Round)')
        plt.ylabel('Точність (%)')
        # Гарантуємо, що вісь X показує тільки цілі раунди
        rounds_unique = df_accuracy['Round'].unique()
        plt.xticks(rounds_unique)
        
        # Налаштування легенди
        plt.legend(title='К-ть вузлів (N)', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('analysis_plots/3_accuracy_convergence.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(" - Збережено: analysis_plots/3_accuracy_convergence.png")

    print("\nАналіз завершено! Всі PNG-витяжки знаходяться у підпапці 'analysis_plots/'.")

if __name__ == "__main__":
    main()
