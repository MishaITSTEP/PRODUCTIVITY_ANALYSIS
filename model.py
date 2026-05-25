import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

# 1. Архітектура легкої нейронної мережі для ресурсообмежених пристроїв
class IoTLiteMLP(nn.Module):
    def __init__(self, input_size=5, hidden_1=16, hidden_2=8):
        super(IoTLiteMLP, self).__init__()
        # Багатошаровий перцептрон (MLP) з 2 прихованими шарами
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            # Вихідний шар: 1 нейрон для бінарної класифікації
            # Ми не використовуємо Sigmoid тут, а застосовуємо BCEWithLogitsLoss для стабільності
            nn.Linear(hidden_2, 1) 
        )

    def forward(self, x):
        return self.network(x)


# Допоміжний клас для роботи з підготовленим CSV-датасетом
class IoTDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        # Останній стовпець - це мітка, решта - ознаки
        self.X = torch.tensor(df.iloc[:, :-1].values, dtype=torch.float32)
        self.y = torch.tensor(df.iloc[:, -1].values, dtype=torch.float32).unsqueeze(1) # Формат [N, 1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 2. Функція для локального навчання моделі
def train(model, dataloader, criterion, optimizer, epochs=2, device='cpu'):
    """Локальне навчання моделі на клієнтському IoT-вузлі."""
    model.train()
    model.to(device)
    
    print(f"Початок навчання на пристрої (Епох: {epochs})...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Очищення градієнтів
            optimizer.zero_grad()
            
            # Прямий прохід
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Зворотний прохід та крок оптимізатора
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * inputs.size(0)
            
            # Обчислення точності на поточному батчі
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        avg_loss = epoch_loss / total
        accuracy = correct / total * 100.0
        print(f"Епоха [{epoch+1}/{epochs}] | Втрати: {avg_loss:.4f} | Точність: {accuracy:.2f}%")
        
    return model

# 3. Функція для оцінки (тестування) моделі
def test(model, dataloader, criterion, device='cpu'):
    """Оцінка моделі на локальних валідаційних даних."""
    model.eval()
    model.to(device)
    
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item() * inputs.size(0)
            
            # Обчислення точності
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = test_loss / total
    accuracy = correct / total * 100.0
    
    print(f"Результат тестування | Втрати: {avg_loss:.4f} | Точність: {accuracy:.2f}%")
    return avg_loss, accuracy


if __name__ == '__main__':
    import os
    
    # Тестова демонстрація роботи на одному з шардів вузлів
    data_path = 'data/node_1.csv'
    
    if os.path.exists(data_path):
        print(f"Завантаження даних з вузла: {data_path}")
        
        # Розділення даних одного вузла на train та test (наприклад, 80/20)
        full_dataset = IoTDataset(data_path)
        train_size = int(0.8 * len(full_dataset))
        test_size = len(full_dataset) - train_size
        
        # Фіксуємо seed для відтворюваності
        generator = torch.Generator().manual_seed(42)
        train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size], generator=generator)
        
        # Створення Dataloader-ів для батчів
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # 1. Ініціалізація моделі
        print("Ініціалізація MLP-моделі...")
        model = IoTLiteMLP(input_size=5) # 5 ознак сенсорів
        criterion = nn.BCEWithLogitsLoss() # Функція втрат для бінарної класифікації
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        
        # 2. Локальне навчання
        print("\n--- Фаза локального навчання (Train) ---")
        train(model, train_loader, criterion, optimizer, epochs=2)
        
        # 3. Локальна оцінка
        print("\n--- Фаза локальної оцінки (Test) ---")
        test(model, test_loader, criterion)
        
    else:
        print(f"Не знайдено файл {data_path}. Будь ласка, спочатку запустіть dataset_prep.py")
