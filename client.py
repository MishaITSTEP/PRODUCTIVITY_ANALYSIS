import argparse
import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from collections import OrderedDict
import os
import psutil
import time
import csv
import datetime
# Імпорт наших модулів для роботи з моделлю та даними
from model import IoTLiteMLP, IoTDataset, train, test

# 4) Створення класу Flower-клієнта NumPyClient
class IoTClient(fl.client.NumPyClient):
    def __init__(self, client_id, model, train_loader, test_loader, criterion, lr=0.01):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def get_parameters(self, config):
        """Отримання локальних ваг (параметрів) моделі для відправки їх серверу."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Встановлення глобальних ваг, отриманих від Flower-сервера."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Локальне навчання (Fit) на IoT-пристрої з моніторингом ресурсів."""
        print("\n--- Отримано запит від сервера на навчання (Fit) ---")
        
        start_time = time.time()
        
        self.set_parameters(parameters)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        epochs = config.get("local_epochs", 2)
        train(self.model, self.train_loader, self.criterion, optimizer, epochs=epochs, device=self.device)
        
        end_time = time.time()
        round_latency = end_time - start_time
        
        # Системні метрики
        cpu_usage = psutil.cpu_percent(interval=None)
        ram_usage = psutil.virtual_memory().used / (1024 * 1024) # in MB
        
        # Збереження метрик клієнта у CSV
        os.makedirs('results', exist_ok=True)
        csv_file = f'results/metrics_node_{self.client_id}.csv'
        file_exists = os.path.isfile(csv_file)
        
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "cpu_usage_percent", "ram_usage_mb", "round_latency_sec"])
            writer.writerow([datetime.datetime.now().isoformat(), cpu_usage, ram_usage, round_latency])
            
        return self.get_parameters(config={}), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        """Оцінка інтегрованої моделі на локальних даних вузла (валідація)."""
        print("\n--- Отримано запит від сервера на валідацію (Evaluate) ---")
        self.set_parameters(parameters)
        
        loss, accuracy = test(self.model, self.test_loader, self.criterion, device=self.device)
        return float(loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}


def main():
    # 1) Приймаємо ідентифікатор із командного рядка (client_id)
    parser = argparse.ArgumentParser(description="Flower Клієнтський IoT-вузол")
    parser.add_argument('--client_id', type=int, required=True, help="Ідентифікатор вузла (наприклад: 1, 2, 3)")
    parser.add_argument('--data_file', type=str, default=None, help="Шлях до конкретного CSV файлу (за замовчуванням node_{client_id}.csv)")
    args = parser.parse_args()

    # 2) Завантаження відповідного CSV файлу
    if args.data_file:
        data_path = args.data_file
    else:
        data_path = f'data/node_{args.client_id}.csv'
    
    if not os.path.exists(data_path):

        print(f"Помилка: Файл {data_path} не знайдено.")
        print("Переконайтеся, що ви згенерували дані за допомогою python dataset_prep.py")
        return

    print(f"[Вузол {args.client_id}] Завантаження даних з {data_path}...")
    full_dataset = IoTDataset(data_path)
    
    # Розбиваємо дані клієнта на train/test для локальної валідації (80/20)
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    
    # Генератор для відтворюваності, щоб даний вузол завжди ділив однаково
    generator = torch.Generator().manual_seed(42 + args.client_id)
    train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size], generator=generator)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 3) Ініціалізація PyTorch-моделі
    print(f"[Вузол {args.client_id}] Ініціалізація архітектури локальної моделі...")
    model = IoTLiteMLP(input_size=5)
    criterion = nn.BCEWithLogitsLoss()

    # 4) Створення класу Flower-клієнта і старт підключення
    client = IoTClient(args.client_id, model, train_loader, test_loader, criterion)
    
    # 5) Підключення до локального сервера (localhost:8080)
    server_address = "127.0.0.1:8080"
    print(f"[Вузол {args.client_id}] Підключення до Flower-сервера за адресою {server_address}...")
    
    # Запуск клієнта. Очікування сервера...
    fl.client.start_numpy_client(
        server_address=server_address,
        client=client
    )

if __name__ == "__main__":
    main()
