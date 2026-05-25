import argparse
import subprocess
import time
import os
import shutil
import sys

def main():
    parser = argparse.ArgumentParser(description="Автоматизатор експериментів Federated Learning для тестування масштабованості")
    parser.add_argument('--nodes', type=int, required=True, help="Кількість клієнтських вузлів (N) для експерименту")
    args = parser.parse_args()

    N = args.nodes
    print(f"[{time.strftime('%H:%M:%S')}] --- Початок експерименту (Масштабованість, N={N} вузлів) ---")

    # 1. Автоматична підготовка датасету
    print(f"[{time.strftime('%H:%M:%S')}] 1) Підготовка даних (нарізка на {N} шардів)...")
    prep_proc = subprocess.run([sys.executable, "dataset_prep.py", "--nodes", str(N)], capture_output=True, text=True)
    if prep_proc.returncode != 0:
        print("Помилка під час підготовки даних!")
        print(prep_proc.stderr)
        return

    # Зберігаємо запущені фонові процеси для керування ними
    processes = []

    try:
        # Очищення старих метрик (якщо є) щоб не змішувати з новими
        if os.path.exists("results"):
            for f in os.listdir("results"):
                if f.endswith(".csv"):
                    os.remove(os.path.join("results", f))

        # 2. Запуск сервера у фоні
        print(f"[{time.strftime('%H:%M:%S')}] 2) Запуск Flower Сервера (очікує {N} клієнтів)...")
        # Передаємо --nodes на сервер
        server_proc = subprocess.Popen([sys.executable, "server.py", "--nodes", str(N)], stdout=subprocess.DEVNULL)
        processes.append(("Server", server_proc))

        # Очікуємо підняття сервера (з запасом часу)
        time.sleep(3)

        # 3. Циклічний запуск N клієнтів у фоні
        print(f"[{time.strftime('%H:%M:%S')}] 3) Запуск {N} клієнтів...")
        for i in range(1, N + 1):
            client_proc = subprocess.Popen([sys.executable, "client.py", "--client_id", str(i)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            processes.append((f"Client_{i}", client_proc))
            # Невеликий інтервал між підключеннями щоб не перевантажити систему
            time.sleep(0.5)

        print(f"[{time.strftime('%H:%M:%S')}] Усі клієнти запущені. Очікування завершення навчання (5 раундів)...")
        print(f"Це може зайняти певний час залежно від кількості вузлів.")
        
        # 4. Очікуємо завершення роботи сервера
        server_proc.wait()
        print(f"[{time.strftime('%H:%M:%S')}] Сервер успішно завершив роботу.")

        # Чекаємо клієнтів для коректного виходу
        for name, p in processes:
            if name != "Server":
                p.wait(timeout=5)

        # 5. Організація метрик
        results_dir = "results"
        target_dir = f"results_{N}_nodes"
        
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir) # видаляємо стару якщо була
            
        print(f"[{time.strftime('%H:%M:%S')}] 4) Збереження метрик до постійної папки: {target_dir}/")
        
        # Переміщуємо дані
        os.makedirs(target_dir, exist_ok=True)
        for filename in os.listdir(results_dir):
            if filename.endswith(".csv"):
                shutil.move(os.path.join(results_dir, filename), os.path.join(target_dir, filename))

        print(f"[{time.strftime('%H:%M:%S')}] --- Експеримент успішно завершено! ---")

    except KeyboardInterrupt:
        print(f"\n[{time.strftime('%H:%M:%S')}] Експеримент перервано користувачем (Ctrl+C)!")
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Сталася непередбачена помилка: {e}")
    finally:
        # 6. Завершення зомбі-процесів при будь-якому закінченні (навіть аварійному)
        for name, p in processes:
            if p.poll() is None: # Якщо процес ще працює
                # print(f"-> Завершення фонового процесу {name} (PID: {p.pid})")
                p.terminate()

if __name__ == "__main__":
    main()
