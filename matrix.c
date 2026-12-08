#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <mpi.h>

#define DISPLAY_LIMIT 8

// Initialize matrices manually or automatically
void initialize_matrices(double *A, double *B, int n, int mode) {
    if (mode == 1) {
        printf("\nEnter elements of Matrix A:\n");

        for (int i = 0; i < n * n; i++) {
            if (scanf("%lf", &A[i]) != 1) {
                fprintf(stderr, "Invalid matrix element.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        printf("\nEnter elements of Matrix B:\n");

        for (int i = 0; i < n * n; i++) {
            if (scanf("%lf", &B[i]) != 1) {
                fprintf(stderr, "Invalid matrix element.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    } else {
        for (int i = 0; i < n * n; i++) {
            A[i] = 1.0;
            B[i] = 2.0;
        }

        printf("\nMatrices initialized automatically.\n");
        printf("All elements of A = 1.0\n");
        printf("All elements of B = 2.0\n");
    }
}

// Display a matrix
void print_matrix(const double *matrix, int n, const char *name) {
    printf("\n%s:\n", name);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.2f\t", matrix[i * n + j]);
        }
        printf("\n");
    }
}

// Matrix multiplication for a given number of rows
void multiply_matrices(
    const double *A,
    const double *B,
    double *C,
    int rows,
    int n
) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;

            for (int k = 0; k < n; k++) {
                sum += A[i * n + k] * B[k * n + j];
            }

            C[i * n + j] = sum;
        }
    }
}

// Verify distributed result against sequential result
int verify_result(
    const double *sequential,
    const double *parallel,
    int n
) {
    for (int i = 0; i < n * n; i++) {
        if (sequential[i] != parallel[i]) {
            return 0;
        }
    }

    return 1;
}

int main(int argc, char *argv[]) {
    int rank, size, n, mode, rows_per_proc;

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;
    double *sequential_C = NULL;

    double *local_A = NULL;
    double *local_C = NULL;

    double start_time, end_time;
    double sequential_time, parallel_time;
    double local_time;
    double speedup, efficiency;

    // Disable standard output buffering
    setbuf(stdout, NULL);

    // Initialize MPI
    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Get input from root process
    if (rank == 0) {
        printf("========================================\n");
        printf("   Distributed Matrix Multiplication\n");
        printf("             Using MPI in C\n");
        printf("========================================\n");

        printf("\nEnter the order of square matrices:\n");

        if (scanf("%d", &n) != 1) {
            fprintf(stderr, "Invalid matrix size.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Broadcast matrix dimension
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Validate matrix dimension
    if (n <= 0 || n % size != 0 || n > INT_MAX / n) {
        if (rank == 0) {
            fprintf(stderr,
                    "Error: Matrix size must be positive, "
                    "divisible by the number of processes, "
                    "and within MPI count limits.\n");
        }

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    rows_per_proc = n / size;

    // Select initialization mode
    if (rank == 0) {
        printf("\nSelect initialization mode:\n");
        printf("1. Manual initialization\n");
        printf("2. Automatic initialization\n");
        printf("Enter your choice:\n");

        if (scanf("%d", &mode) != 1 ||
            (mode != 1 && mode != 2)) {
            fprintf(stderr, "Invalid choice.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Allocate memory on all processes
    B = malloc((size_t)n * n * sizeof(double));

    local_A = malloc(
        (size_t)rows_per_proc * n * sizeof(double)
    );

    local_C = malloc(
        (size_t)rows_per_proc * n * sizeof(double)
    );

    // Allocate full matrices on root process
    if (rank == 0) {
        A = malloc((size_t)n * n * sizeof(double));
        C = malloc((size_t)n * n * sizeof(double));

        sequential_C = malloc(
            (size_t)n * n * sizeof(double)
        );
    }

    // Check memory allocation
    if (!B || !local_A || !local_C ||
        (rank == 0 && (!A || !C || !sequential_C))) {

        fprintf(stderr,
                "Memory allocation failed on process %d.\n",
                rank);

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Initialize matrices and perform sequential multiplication
    if (rank == 0) {
        initialize_matrices(A, B, n, mode);

        printf("\nPerforming sequential multiplication...\n");

        start_time = MPI_Wtime();

        multiply_matrices(A, B, sequential_C, n, n);

        end_time = MPI_Wtime();

        sequential_time = end_time - start_time;

        printf("Performing distributed multiplication...\n");
    }

    // Synchronize processes before parallel computation
    MPI_Barrier(MPI_COMM_WORLD);

    start_time = MPI_Wtime();

    // Broadcast Matrix B to all processes
    MPI_Bcast(
        B, n * n, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    // Distribute rows of Matrix A among processes
    MPI_Scatter(
        A, rows_per_proc * n, MPI_DOUBLE,
        local_A, rows_per_proc * n, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    // Perform local matrix multiplication
    multiply_matrices(
        local_A, B, local_C, rows_per_proc, n
    );

    // Gather partial results into Matrix C
    MPI_Gather(
        local_C, rows_per_proc * n, MPI_DOUBLE,
        C, rows_per_proc * n, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    // Synchronize all processes
    MPI_Barrier(MPI_COMM_WORLD);

    end_time = MPI_Wtime();

    local_time = end_time - start_time;

    // Obtain maximum execution time among all processes
    MPI_Reduce(
        &local_time, &parallel_time,
        1, MPI_DOUBLE, MPI_MAX,
        0, MPI_COMM_WORLD
    );

    // Display results on root process
    if (rank == 0) {

        // Display complete matrices only for small dimensions
        if (n <= DISPLAY_LIMIT) {
            print_matrix(A, n, "Matrix A");
            print_matrix(B, n, "Matrix B");
            print_matrix(C, n, "Resultant Matrix C (A x B)");
        }

        // Calculate performance metrics
        speedup = parallel_time > 0.0
                  ? sequential_time / parallel_time
                  : 0.0;

        efficiency = (speedup / size) * 100.0;

        printf("\n========================================\n");
        printf("          PERFORMANCE RESULTS\n");
        printf("========================================\n");

        printf("Matrix size             : %d x %d\n", n, n);
        printf("Number of processes     : %d\n", size);
        printf("Rows per process        : %d\n", rows_per_proc);

        printf("Sequential time         : %.6f seconds\n",
               sequential_time);

        printf("Parallel time           : %.6f seconds\n",
               parallel_time);

        printf("Speedup                 : %.4fx\n", speedup);
        printf("Efficiency              : %.2f%%\n", efficiency);

        // Verify distributed result
        printf("Result verification     : %s\n",
               verify_result(sequential_C, C, n)
               ? "PASSED" : "FAILED");

        // Sample verification for automatic initialization
        if (mode == 2) {
            printf("Sample result C[0][0]   : %.2f\n", C[0]);
            printf("Expected result         : %.2f\n", n * 2.0);
        }

        printf("========================================\n");

        // Release root process memory
        free(A);
        free(C);
        free(sequential_C);
    }

    // Release local memory
    free(B);
    free(local_A);
    free(local_C);

    // Terminate MPI
    MPI_Finalize();

    return EXIT_SUCCESS;
}