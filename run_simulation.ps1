# run_simulation.ps1
Write-Host "Ініціалізація симуляції Federated Learning (1 Сервер + 3 Клієнти)..." -ForegroundColor Green

# 1. Запуск центрального сервера у новому вікні
Write-Host "Запуск центрального сервера Flower (очікує 3 клієнти)..." -ForegroundColor Cyan
Start-Process "python" -ArgumentList "server.py"

# Даємо серверу кілька секунд на старт
Start-Sleep -Seconds 3

# 2. Запуск 3 клієнтів (кожен у своєму вікні)
Write-Host "Підключення Клієнта 1..." -ForegroundColor Yellow
Start-Process "python" -ArgumentList "client.py", "--client_id", "1"

Write-Host "Підключення Клієнта 2..." -ForegroundColor Yellow
Start-Process "python" -ArgumentList "client.py", "--client_id", "2"

Write-Host "Підключення Клієнта 3..." -ForegroundColor Yellow
Start-Process "python" -ArgumentList "client.py", "--client_id", "3"

Write-Host "`nСимуляція запущена! На вашому екрані відкрито 4 окремих вікна з процесами." -ForegroundColor Green
Write-Host "Спостерігайте за вікном сервера, де відбувається агрегація 5 раундів (FedAvg)."
