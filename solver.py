import numpy as np

N_values = [10, 20, 40]
x_eval = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

results = {}

for N in N_values:
    h = 1.0 / N
    n_internal = N - 1

    A = np.zeros((n_internal, n_internal))
    np.fill_diagonal(A, 2.0)
    np.fill_diagonal(A[1:], -1.0)
    np.fill_diagonal(A[:, 1:], -1.0)
    A = A / (h**2)

    F = np.full(n_internal, 2.0)

    q = np.linalg.solve(A, F)

    q_eval = []
    for x in x_eval:
        idx = int(round(x / h)) - 1
        if 0 <= idx < len(q):
            q_eval.append(q[idx])
        else:
            q_eval.append(None)

    results[N] = q_eval

exact_solution = x_eval * (1.0 - x_eval)

header = f"{'x':<5} | {'N=10':<22} | {'N=20':<22} | {'N=40':<22} | {'Точний'}"
print(header)
print("-" * len(header))

for i, x in enumerate(x_eval):
    v10  = f"{results[10][i]}"
    v20  = f"{results[20][i]}"
    v40  = f"{results[40][i]}"
    vex  = f"{exact_solution[i]}"
    print(f"{x:<7.1f} | {v10:<22} | {v20:<22} | {v40:<22} | {vex}")