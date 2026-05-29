import numpy as np
import time


def gaussian_elimination_python(A_matrix, b_vector):


    A = A_matrix.astype(np.float64, copy=True)
    b = b_vector.astype(np.float64, copy=True)
    N = len(b)

    for k in range(N):
        # 1. Поиск максимального по модулю элемента в k-м столбце (начиная с k-й строки)
        pivot_row = k + np.argmax(np.abs(A[k:, k]))

        # 2. Перестановка строк (точка синхронизации данных)
        if pivot_row != k:
            A[[k, pivot_row]] = A[[pivot_row, k]]
            b[[k, pivot_row]] = b[[pivot_row, k]]

        if abs(A[k, k]) < 1e-12:
            raise ValueError("Матрица вырождена или близка к вырожденной.")

        # 3. Векторизованный (параллельный) шаг исключения элементов под диагональю
        if k < N - 1:
            factors = A[k + 1:, k] / A[k, k]
            A[k + 1:, k:] -= factors[:, np.newaxis] * A[k, k:]
            b[k + 1:] -= factors * b[k]

    # 4. Обратный ход (последовательный)
    x = np.zeros(N)
    for i in range(N - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]

    return x


if __name__ == "__main__":
    # Демонстрационный запуск для N = 50
    N = 50
    np.random.seed(42)
    A = np.random.rand(N, N) + np.eye(N) * N  # диагональное преобладание для устойчивости
    b = np.random.rand(N)

    start = time.time()
    x = gaussian_elimination_python(A, b)
    end = time.time()

    print(f"Python (N={N}): Успешно выполнено за {(end - start) * 1000:.3f} мс")
    print(f"Норма невязки ||Ax - b||: {np.linalg.norm(np.dot(A, x) - b):.2e}")