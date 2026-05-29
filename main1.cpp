#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <omp.h>


std::vector<double> gaussian_elimination_omp(std::vector<std::vector<double>> A, std::vector<double> b) {
    int N = b.size();

    for (int k = 0; k < N; ++k) {
        
        int pivot_row = k;
        double max_val = std::abs(A[k][k]);
        for (int i = k + 1; i < N; ++i) {
            if (std::abs(A[i][k]) > max_val) {
                max_val = std::abs(A[i][k]);
                pivot_row = i;
            }
        }

      
        if (pivot_row != k) {
            std::swap(A[k], A[pivot_row]);
            std::swap(b[k], b[pivot_row]);
        }

        if (std::abs(A[k][k]) < 1e-12) {
            std::cerr << "Ошибка: Матрица вырождена." << std::endl;
            return std::vector<double>();
        }

        
#pragma omp parallel for schedule(dynamic)
        for (int i = k + 1; i < N; ++i) {
            double factor = A[i][k] / A[k][k];
            for (int j = k; j < N; ++j) {
                A[i][j] -= factor * A[k][j];
            }
            b[i] -= factor * b[k];
        }
    }

    
    std::vector<double> x(N, 0.0);
    for (int i = N - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < N; ++j) {
            sum += A[i][j] * x[j];
        }
        x[i] = (b[i] - sum) / A[i][i];
    }

    return x;
}

int main() {
    setlocale(LC_ALL, "Russian");
    
    int N = 1000; // Можно менять под ваши задачи (1, 50, 100, 1000)

   
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dis(0.1, 1.0);

    std::vector<std::vector<double>> A(N, std::vector<double>(N));
    std::vector<double> b(N);

    
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i][j] = dis(gen);
        }
        A[i][i] += N;
        b[i] = dis(gen);
    }

    
    auto start = std::chrono::high_resolution_clock::now();
    std::vector<double> x = gaussian_elimination_omp(A, b);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "C++ OMP (N=" << N << ") успешно выполнено за " << duration.count() << " мс" << std::endl;
    std::cout << "Использовано потоков OpenMP: " << omp_get_max_threads() << std::endl;

    return 0;
}





    







