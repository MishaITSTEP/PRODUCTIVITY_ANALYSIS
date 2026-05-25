import flwr as fl
import os
import pandas as pd
import psutil
import time
import csv
import datetime
import argparse

def weighted_average(metrics):
    # Метрики - це список кортежів (num_examples, metrics)
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}



class MonitoredFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.round_start_time = None
        
    def configure_fit(self, server_round, parameters, client_manager):
        self.round_start_time = time.time()
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        agg_start_time = time.time()
        cpu_before = psutil.cpu_percent(interval=None)
        mem_before = psutil.virtual_memory().used / (1024 * 1024)
        
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        agg_end_time = time.time()
        agg_latency = agg_end_time - agg_start_time
        round_latency = agg_end_time - self.round_start_time if self.round_start_time else 0
        
        cpu_after = psutil.cpu_percent(interval=None)
        mem_after = psutil.virtual_memory().used / (1024 * 1024)
        
        os.makedirs('results', exist_ok=True)
        file_exists = os.path.isfile("results/metrics_server.csv")
        with open("results/metrics_server.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["round", "timestamp", "cpu_before_agg", "mem_before_agg_mb", "cpu_after_agg", "mem_after_agg_mb", "agg_latency_sec", "round_latency_sec"])
            writer.writerow([
                server_round, 
                datetime.datetime.now().isoformat(),
                cpu_before, mem_before, 
                cpu_after, mem_after, 
                agg_latency, round_latency
            ])
            
        return aggregated_parameters, aggregated_metrics

def main():
    parser = argparse.ArgumentParser(description="Flower Центральний Сервер")
    parser.add_argument('--nodes', type=int, default=3, help="Очікувана кількість клієнтів (N)")
    args = parser.parse_args()

    N = args.nodes

    print("--- Запуск Центрального Flower Сервера ---")
    print("Стратегія агрегації: Federated Averaging (FedAvg)")
    print(f"Очікування підключення мінімум {N} IoT-вузлів (клієнтів)...\n")
    
    os.makedirs('results', exist_ok=True)

    strategy = MonitoredFedAvg(
        fraction_fit=1.0,          
        fraction_evaluate=1.0,     
        min_fit_clients=N,         
        min_evaluate_clients=N,    
        min_available_clients=N,   
        evaluate_metrics_aggregation_fn=weighted_average, # Додаємо агрегацію точності
    )

    history = fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )

    print("\n--- Збереження результатів симуляції ---")
    loss_distributed = history.losses_distributed
    accuracy_distributed = history.metrics_distributed.get("accuracy", [])

    rounds = [r for r, _ in loss_distributed]
    losses = [val for _, val in loss_distributed]
    accs = [val for _, val in accuracy_distributed] if accuracy_distributed else [0] * len(rounds)

    df_results = pd.DataFrame({
        "Round": rounds,
        "Loss": losses,
        "Accuracy": accs
    })

    df_results.to_csv('results/metrics.csv', index=False)
    print(f"Метрики збережено у: results/metrics.csv")


if __name__ == "__main__":
    main()
