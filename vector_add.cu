
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <omp.h>
#include <cuda_runtime.h>

#define N 1048576
#define BLOCK_SIZE 256

__global__ void add_vectors_gpu(float *A, float *B, float *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    size_t size = N * sizeof(float);

    float *A = (float*)malloc(size);
    float *B = (float*)malloc(size);
    float *C_cpu = (float*)malloc(size);
    float *C_gpu = (float*)malloc(size);

    for (int i = 0; i < N; i++) {
        A[i] = i * 1.0f;
        B[i] = i * 2.0f;
    }

    double start_cpu = omp_get_wtime();

    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        C_cpu[i] = A[i] + B[i];
    }

    double end_cpu = omp_get_wtime();
    double time_cpu = end_cpu - start_cpu;

    float *d_A, *d_B, *d_C;

    // Inicializar CUDA antes de medir para evitar contar el costo inicial del contexto
    cudaFree(0);

    double start_gpu_total = omp_get_wtime();

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    int grid_size = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cudaEvent_t start_kernel, end_kernel;
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&end_kernel);

    cudaEventRecord(start_kernel);

    add_vectors_gpu<<<grid_size, BLOCK_SIZE>>>(d_A, d_B, d_C, N);

    cudaEventRecord(end_kernel);
    cudaEventSynchronize(end_kernel);

    float time_kernel_ms = 0.0f;
    cudaEventElapsedTime(&time_kernel_ms, start_kernel, end_kernel);

    cudaMemcpy(C_gpu, d_C, size, cudaMemcpyDeviceToHost);

    double end_gpu_total = omp_get_wtime();
    double time_gpu_total = end_gpu_total - start_gpu_total;

    bool correct = true;

    for (int i = 0; i < N; i++) {
        if (fabs(C_cpu[i] - C_gpu[i]) > 1e-5) {
            correct = false;
            break;
        }
    }

    double speedup_total = time_cpu / time_gpu_total;
    double speedup_kernel = time_cpu / (time_kernel_ms / 1000.0);

    std::cout << "Elementos: " << N << std::endl;
    std::cout << "Bloques: " << grid_size << std::endl;
    std::cout << "Hilos por bloque: " << BLOCK_SIZE << std::endl;

    std::cout << "\nTiempo CPU OpenMP: " << time_cpu << " segundos" << std::endl;
    std::cout << "Tiempo GPU total CUDA: " << time_gpu_total << " segundos" << std::endl;
    std::cout << "Tiempo solo Kernel CUDA: " << time_kernel_ms << " ms" << std::endl;

    std::cout << "\nSpeedup total CPU/GPU: " << speedup_total << std::endl;
    std::cout << "Speedup solo Kernel CPU/Kernel: " << speedup_kernel << std::endl;

    std::cout << "\nResultado correcto: " << (correct ? "Si" : "No") << std::endl;

    cudaEventDestroy(start_kernel);
    cudaEventDestroy(end_kernel);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(A);
    free(B);
    free(C_cpu);
    free(C_gpu);

    return 0;
}
