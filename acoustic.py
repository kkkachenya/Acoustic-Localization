import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

L = 1.0  # Довжина області (м)
c = 330.0  # Швидкість звуку (м/с)
rho = 1.225  # Густина (кг/м³)
f_hz = 800.0  # Частота (Гц)
omega = 2 * np.pi * f_hz

N = 300
h = L / N
N_nodes = N + 1
x_nodes = np.linspace(0, L, N_nodes)

A_diag = np.full(N_nodes, 2.0 * rho * c ** 2 / h)
A_diag[0] = rho * c ** 2 / h
A_diag[-1] = rho * c ** 2 / h
A_off = np.full(N_nodes - 1, -1.0 * rho * c ** 2 / h)

M_diag = np.full(N_nodes, 4.0 * rho * h / 6.0)
M_diag[0] = 2.0 * rho * h / 6.0
M_diag[-1] = 2.0 * rho * h / 6.0
M_off = np.full(N_nodes - 1, 1.0 * rho * h / 6.0)

K_diag = A_diag - omega ** 2 * M_diag
K_off = A_off - omega ** 2 * M_off
K = sp.diags([K_diag, K_off, K_off], [0, 1, -1], format='csr')


def solve_point_source(x_star, amplitude=1000.0):
    F = np.zeros(N_nodes)
    idx = int(x_star // h)
    xi = (x_star - idx * h) / h
    if idx < N_nodes:
        F[idx] += amplitude * (1.0 - xi)
    if idx + 1 < N_nodes:
        F[idx + 1] += amplitude * xi

    U = spla.spsolve(K, F)
    return U


print("--- Етап 1: Перевірка граничних умов та симетрії ---")
test_positions = [0.5, 0.2, 0.8]
colors = ['blue', 'green', 'red']

plt.figure(figsize=(10, 6))

for pos, col in zip(test_positions, colors):
    U = solve_point_source(pos)

    p = np.zeros(N_nodes)
    p[1:-1] = -rho * c ** 2 * (U[2:] - U[:-2]) / (2 * h)
    p[0] = -rho * c ** 2 * (U[1] - U[0]) / h
    p[-1] = -rho * c ** 2 * (U[-1] - U[-2]) / h

    plt.plot(x_nodes, p, label=f'Джерело x* = {pos}', color=col, alpha=0.8)

    print(f"Джерело x*={pos}: Тиск на краях: p(0)={p[0]:.2e}, p(L)={p[-1]:.2e} (має бути близько 0)")

plt.title('Розподіл акустичного тиску (Етап 1)')
plt.xlabel('Координата x (м)')
plt.ylabel('Акустичний тиск p(x)')
plt.grid(True)
plt.legend()
plt.show()

print("\n--- Етап 2: Симуляція генерації датасету ---")

mics_x = np.linspace(0.1, 0.9, 9)
mics_idx = np.round(mics_x / h).astype(int)

num_samples = 5
dataset = []

for _ in range(num_samples):
    x_star = np.random.uniform(0.1, 0.9)
    U = solve_point_source(x_star)

    p_mics = -rho * c ** 2 * (U[mics_idx + 1] - U[mics_idx - 1]) / (2 * h)

    sample = [x_star] + list(p_mics)
    dataset.append(sample)

print(f"Згенеровано {num_samples} зразків.")
print("Приклад одного рядка датасету (Координата x*, 9 тисків):")
print([round(val, 4) for val in dataset[0]])