import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import time
import joblib
import os
import tkinter as tk
from tkinter import ttk, messagebox

L = 1.0  # Довжина області (м)
c = 330.0  # Швидкість звуку (м/с)
rho = 1.225  # Густина (кг/м³)
f_hz = 800.0  # Частота Шахеда (Гц)
omega = 2 * np.pi * f_hz

N = 300
h = L / N
N_nodes = N + 1
x_nodes = np.linspace(0, L, N_nodes)

A_diag = np.full(N_nodes, 2.0 * rho * c ** 2 / h)
A_diag[0], A_diag[-1] = rho * c ** 2 / h, rho * c ** 2 / h
A_off = np.full(N_nodes - 1, -1.0 * rho * c ** 2 / h)

M_diag = np.full(N_nodes, 4.0 * rho * h / 6.0)
M_diag[0], M_diag[-1] = 2.0 * rho * h / 6.0, 2.0 * rho * h / 6.0
M_off = np.full(N_nodes - 1, 1.0 * rho * h / 6.0)

K_diag = A_diag - omega ** 2 * M_diag
K_off = A_off - omega ** 2 * M_off
K = sp.diags([K_diag, K_off, K_off], [0, 1, -1], format='csr')


def solve_point_source(x_star, amplitude=1000.0):
    F = np.zeros(N_nodes)
    idx = int(x_star // h)
    xi = (x_star - idx * h) / h
    if idx < N_nodes: F[idx] += amplitude * (1.0 - xi)
    if idx + 1 < N_nodes: F[idx + 1] += amplitude * xi
    U = spla.spsolve(K, F)
    return U


mics_x = np.linspace(0.1, 0.9, 9)
mics_idx = np.round(mics_x / h).astype(int)


def get_mic_pressures(U):
    return -rho * c ** 2 * (U[mics_idx + 1] - U[mics_idx - 1]) / (2 * h)


DATASET_FILE = 'acoustic_dataset.npz'
MODEL_FILE = 'acoustic_mlp_model.pkl'
SCALER_FILE = 'acoustic_scaler.pkl'
NUM_SAMPLES = 15000

if os.path.exists(MODEL_FILE) and os.path.exists(DATASET_FILE):
    print("--- Завантаження збереженої моделі та бази даних ---")
    data = np.load(DATASET_FILE)
    X_data, y_data = data['X'], data['y']
    mlp = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
else:
    print(f"--- ПЕРШИЙ ЗАПУСК: Генеруємо датасет {NUM_SAMPLES} зразків ---")
    X_data, y_data = [], []
    start_gen = time.time()
    for _ in range(NUM_SAMPLES):
        x_s = np.random.uniform(0.05, 0.95)
        X_data.append(get_mic_pressures(solve_point_source(x_s)))
        y_data.append(x_s)
    X_data, y_data = np.array(X_data), np.array(y_data)
    np.savez(DATASET_FILE, X=X_data, y=y_data)
    print(f"Генерація завершена за {time.time() - start_gen:.2f} с.")

    print("--- Тренування нейромережі MLP (128, 64, 32) ---")
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(X_data, y_data, test_size=0.2,
                                                                            random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_full)

    mlp = MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam',
                       max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=42, verbose=True)
    mlp.fit(X_train_sc, y_train_full)

    joblib.dump(mlp, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    print("Модель успішно натреновано!")

X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
X_test_scaled = scaler.transform(X_test)
y_pred = mlp.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f"MAE:  {mae*1000:.4f} мм")
print(f"MSE:  {mse*1e6:.4f} мм²")
print(f"RMSE: {rmse*1000:.4f} мм")


def plot_pressure():
    fig, ax = plt.subplots(figsize=(9, 5))
    for x_s, col, lbl in [(0.2, 'royalblue', 'x*=0.2'), (0.5, 'seagreen', 'x*=0.5'), (0.8, 'tomato', 'x*=0.8')]:
        U = solve_point_source(x_s)
        P = -rho * c ** 2 * np.gradient(U, h)
        ax.plot(x_nodes, P, color=col, label=lbl)
    ax.set_title('Розподіл акустичного тиску p(x) (МСЕ модель)');
    ax.legend();
    ax.grid(True)
    plt.show()


def plot_accuracy():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.3, color='royalblue', s=8)
    axes[0].plot([0, 1], [0, 1], 'k--', label='Ідеал');
    axes[0].set_title('Справжнє vs Передбачене');
    axes[0].grid(True)
    axes[1].plot(mlp.loss_curve_, color='royalblue');
    axes[1].set_title('Крива навчання (Loss)');
    axes[1].set_yscale('log');
    axes[1].grid(True)
    plt.show()


def plot_noise():
    levels = [0.0, 0.02, 0.05, 0.10, 0.20]
    maes = []
    print("\n" + "=" * 45 + "\n ТАБЛИЦЯ: Стійкість до шуму\n" + "=" * 45)
    print(f"{'Шум (%)':<15} | {'MAE (м)':<15}")
    for n in levels:
        X_n = X_test_scaled * (1 + n * np.random.randn(*X_test_scaled.shape))
        mae = mean_absolute_error(y_test, mlp.predict(X_n))
        maes.append(mae);
        print(f"{n * 100:<15.1f} | {mae:.6f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([n * 100 for n in levels], maes, marker='o', color='tomato', lw=2)
    ax.set_title('Стійкість ШІ до зашумлення датчиків');
    ax.grid(True)
    plt.show()

def plot_histogram():
    errors_mm = (y_pred - y_test) * 1000.0

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors_mm, bins=50, color='seagreen', edgecolor='black', alpha=0.8)
    ax.set_title('Гістограма розподілу похибок локалізації');
    ax.set_xlabel('Похибка, мм');
    ax.set_ylabel('Кількість зразків (test set)');
    ax.grid(True)
    plt.show()
def plot_learning_curve():
    messagebox.showinfo("Аналіз", "Будується порівняння обсягів даних (зачекайте ~10 с)...")
    sizes = [1000, 3000, 5000, 10000, len(X_train)]
    maes = []
    print("\n" + "=" * 45 + "\n ТАБЛИЦЯ: Вплив обсягу даних\n" + "=" * 45)
    print(f"{'Кількість зразків':<20} | {'MAE (м)':<15}")
    for n in sizes:
        m = MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=300, random_state=42, early_stopping=True)
        m.fit(scaler.transform(X_train[:n]), y_train[:n])
        mae = mean_absolute_error(y_test, m.predict(X_test_scaled))
        maes.append(mae);
        print(f"{n:<20} | {mae:.6f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, maes, marker='o', color='seagreen', lw=2)
    ax.set_title('Похибка залежно від кількості даних');
    ax.grid(True)
    plt.show()


def interactive_predict(*args):
    x_true = slider.get()
    U = solve_point_source(x_true)
    p_mics = get_mic_pressures(U)
    x_pred = mlp.predict(scaler.transform([p_mics]))[0]
    lbl_true.config(text=f"Позиція об'єкта (x*): {x_true:.4f} м")
    lbl_pred.config(text=f"Визначено ШІ: {x_pred:.4f} м")
    lbl_err.config(text=f"Похибка локалізації: {abs(x_true - x_pred) * 1000:.2f} мм")


def plot_convergence():
    N_values = [50, 100, 200, 400, 800]
    x_star = 0.5
    mics_x_ref = np.linspace(0.1, 0.9, 9)

    results = {}

    for N_test in N_values:
        h_test = L / N_test
        N_nodes_test = N_test + 1

        A_d = np.full(N_nodes_test, 2.0 * rho * c ** 2 / h_test)
        A_d[0] = rho * c ** 2 / h_test
        A_d[-1] = rho * c ** 2 / h_test
        A_o = np.full(N_nodes_test - 1, -rho * c ** 2 / h_test)

        M_d = np.full(N_nodes_test, 4.0 * rho * h_test / 6.0)
        M_d[0] = 2.0 * rho * h_test / 6.0
        M_d[-1] = 2.0 * rho * h_test / 6.0
        M_o = np.full(N_nodes_test - 1, rho * h_test / 6.0)

        K_d = A_d - omega ** 2 * M_d
        K_o = A_o - omega ** 2 * M_o
        K_test = sp.diags([K_d, K_o, K_o], [0, 1, -1], format='csr')

        F = np.zeros(N_nodes_test)
        idx = int(x_star // h_test)
        xi = (x_star - idx * h_test) / h_test
        F[idx] += 1000.0 * (1.0 - xi)
        F[idx + 1] += 1000.0 * xi
        U = spla.spsolve(K_test, F)

        mics_idx_test = np.round(mics_x_ref / h_test).astype(int)
        p_mics = -rho * c ** 2 * (U[mics_idx_test + 1] - U[mics_idx_test - 1]) / (2 * h_test)
        results[N_test] = p_mics

    print("\n" + "=" * 70)
    print(" АНАЛІЗ ЗБІЖНОСТІ: тиск у мікрофонах при x*=0.5, різні N")
    print("=" * 70)
    print(f"{'Мікрофон x':<12}", end="")
    for N_test in N_values:
        print(f"| {'N=' + str(N_test):<14}", end="")
    print()
    print("-" * 70)
    for i, mx in enumerate(mics_x_ref):
        print(f"{mx:<12.1f}", end="")
        for N_test in N_values:
            print(f"| {results[N_test][i]:<14.4f}", end="")
        print()

    ref = results[800]
    diffs = [np.max(np.abs(results[N_test] - ref)) for N_test in N_values[:-1]]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(N_values[:-1], diffs, marker='o', color='royalblue', lw=2)
    ax.set_title('Збіжність МСЕ: відхилення від розв\'язку N=800')
    ax.set_xlabel('Кількість елементів N')
    ax.set_ylabel('Максимальне відхилення тиску')
    ax.grid(True)
    plt.show()

root = tk.Tk()
root.title("Акустична локалізація: МСЕ + Нейромережа")
root.geometry("520x580")
root.configure(padx=20, pady=20)

ttk.Label(root, text="ІНТЕРАКТИВНИЙ МОНІТОРИНГ", font=("Arial", 12, "bold")).pack(pady=5)
slider = tk.Scale(root, from_=0.05, to_=0.95, resolution=0.001, orient="horizontal", length=400,
                  command=interactive_predict)
slider.set(0.5);
slider.pack(pady=10)

frame_res = ttk.Frame(root, relief="groove", padding=10)
frame_res.pack(fill="x", pady=5)
lbl_true = ttk.Label(frame_res, text="-", foreground="blue");
lbl_true.pack()
lbl_pred = ttk.Label(frame_res, text="-", foreground="green");
lbl_pred.pack()
lbl_err = ttk.Label(frame_res, text="-", foreground="red", font=("Arial", 10, "bold"));
lbl_err.pack()

ttk.Separator(root, orient='horizontal').pack(fill='x', pady=15)
ttk.Label(root, text=" НАУКОВИЙ АНАЛІЗ (ГРАФІКИ ТА ТАБЛИЦІ)", font=("Arial", 12, "bold")).pack(pady=5)

btns = [("1. Фізична модель: Хвилі тиску", plot_pressure),
        ("2. Точність та збіжність навчання", plot_accuracy),
        ("3. Гістограма похибок ", plot_histogram),
        ("4. Стійкість до шуму датчиків", plot_noise),
        ("5. Аналіз обсягу даних ", plot_learning_curve),
        ("6. Збіжність МСЕ-схеми", plot_convergence)]

for txt, cmd in btns:
    ttk.Button(root, text=txt, command=cmd).pack(fill="x", pady=3)

interactive_predict()
root.mainloop()