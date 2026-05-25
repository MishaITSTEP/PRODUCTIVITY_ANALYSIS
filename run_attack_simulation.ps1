# run_attack_simulation.ps1
Write-Host "--- Ініціалізація симуляції АТАКИ (Data Poisoning) ---" -ForegroundColor Red
Write-Host "Сценарій: Клієнти 1 та 2 - чесні, Клієнт 3 - ЗЛОВМИСНИЙ (інверсія міток)." -ForegroundColor Yellow

# 1. Підготовка отруєних даних
Write-Host "Крок 1: Генерація отруєного датасету для вузла 3..." -ForegroundColor Gray
python malicious_client_prep.py

# 2. Очищення старих результатів
if (Test-Path "results/metrics.csv") { Remove-Item "results/metrics.csv" }

# 3. Запуск центрального сервера
Write-Host "Крок 2: Запуск сервера (очікує 3 клієнти)..." -ForegroundColor Cyan
Start-Process "python" -ArgumentList "server.py"
Start-Sleep -Seconds 5

# 4. Запуск клієнтів
Write-Host "Крок 3: Підключення чесних клієнтів (1 та 2)..." -ForegroundColor Green
Start-Process "python" -ArgumentList "client.py", "--client_id", "1"
Start-Process "python" -ArgumentList "client.py", "--client_id", "2"

Write-Host "Крок 4: Підключення ЗЛОВМИСНОГО клієнта (3) з отруєними даними..." -ForegroundColor Red
Start-Process "python" -ArgumentList "client.py", "--client_id", "3", "--data_file", "data/node_3_malicious.csv"

Write-Host "`nАТАКА ЗАПУЩЕНА! Спостерігайте, як зловмисний Node 3 впливає на загальну точність у вікні сервера." -ForegroundColor Red
Write-Host "Після завершення 5 раундів, запустіть 'python plot_results.py' для візуалізації шкоди." -ForegroundColor Yellow
