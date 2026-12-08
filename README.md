# Distributed Matrix Multiplication Using MPI in C

## Objective

To implement distributed matrix multiplication using the Message Passing Interface (MPI) in C, distribute computational workload among multiple processes, and analyse parallel performance in terms of execution time, speedup, and efficiency.

## Overview

The program multiplies two square matrices using both sequential and distributed approaches. Matrix A is divided into equal row blocks among MPI processes, while Matrix B is broadcast to every process. Each process computes its assigned rows independently, and the partial results are gathered by the root process to construct the resultant matrix.

## Features

- Dynamic matrix dimensions.
- Manual and automatic matrix initialization.
- Row-wise workload distribution.
- Sequential and parallel execution time measurement.
- Speedup and efficiency calculation.
- Verification of distributed results against sequential results.
- Complete matrix display for dimensions up to 8 × 8.
- Input validation and memory allocation checks.

## Requirements

- C compiler (GCC)
- MPI implementation (OpenMPI)
- Linux or another MPI-compatible operating system

### Installation on Ubuntu

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev
```

## Compilation

```bash
mpicc -O2 matrix.c -o matrix
```

## Execution

Run the program with two MPI processes:

```bash
mpirun -np 2 ./matrix
```

To run with four processes:

```bash
mpirun -np 4 ./matrix
```

### Local OpenMPI troubleshooting

If OpenMPI reports a TCP network interface pairing error when running on a single machine, use shared-memory communication instead:

```bash
mpirun --mca pml ob1 --mca btl self,sm --stdin 0 -np 2 ./matrix
```

This workaround was used for local execution. It is not required on a normally configured MPI installation and restricts MPI data communication to the same machine.

## Algorithm

1. Initialize MPI and obtain the rank and total number of processes.
2. Read the matrix dimension and initialization mode on the root process.
3. Broadcast the matrix dimension to all processes.
4. Allocate memory and initialize matrices A and B on the root process.
5. Perform sequential matrix multiplication and record its execution time.
6. Synchronize all processes and start the parallel timer.
7. Broadcast Matrix B to all processes using `MPI_Bcast()`.
8. Distribute equal row blocks of Matrix A using `MPI_Scatter()`.
9. Compute partial matrix products independently on each process.
10. Gather the partial results using `MPI_Gather()`.
11. Synchronize processes and obtain the maximum elapsed time using `MPI_Reduce()`.
12. Verify the result, calculate performance metrics, release memory, and finalize MPI.

## MPI Functions Used

| Function | Purpose |
| --- | --- |
| `MPI_Init()` | Initialize the MPI environment |
| `MPI_Comm_rank()` | Obtain the rank of the current process |
| `MPI_Comm_size()` | Obtain the total number of processes |
| `MPI_Bcast()` | Broadcast data from the root to all processes |
| `MPI_Scatter()` | Distribute equal blocks of Matrix A |
| `MPI_Gather()` | Collect partial results on the root process |
| `MPI_Barrier()` | Synchronize processes |
| `MPI_Wtime()` | Measure elapsed wall-clock time |
| `MPI_Reduce()` | Obtain the maximum parallel execution time |
| `MPI_Abort()` | Terminate execution on an unrecoverable error |
| `MPI_Finalize()` | Finalize the MPI environment |

## Sample Input and Expected Result

For two processes, select manual initialization and enter:

```text
Matrix order: 2
Initialization mode: 1
Matrix A:
1 2
3 4
Matrix B:
5 6
7 8
```

Expected resultant matrix:

```text
19.00  22.00
43.00  50.00
```

For automatic initialization, select mode `2`. Every element of A is initialized to `1.0` and every element of B to `2.0`. For a matrix order of 512, every resultant element should equal `1024.0`.

## Performance Analysis

Let `n` be the matrix dimension and `p` the number of MPI processes.

| Metric | Formula |
| --- | --- |
| Sequential computational complexity | O(n³) |
| Parallel computational complexity per process (excluding communication) | O(n³/p) |
| Rows assigned per process | n/p |
| Speedup | Sequential time / Parallel time |
| Efficiency (%) | (Speedup / p) × 100 |

Parallel execution time includes matrix distribution, local computation, result collection, and synchronization. Sequential and parallel execution use the same multiplication function.

Suggested benchmark: use automatic initialization with matrix order 512 and repeat the execution with 1, 2, 4, and 8 processes, subject to available MPI slots. Actual timings depend on hardware, compiler optimization, and communication overhead. Small matrices may exhibit speedup below one because communication overhead dominates computation.

## Limitations

- Only square matrices are supported.
- The matrix dimension must be divisible by the number of processes.
- Each process stores a complete copy of Matrix B.
- Result verification uses exact floating-point comparison against the sequential result.
- Local shared-memory execution demonstrates MPI message passing on one machine; it does not measure inter-machine network performance.

## Conclusion

The implementation demonstrates row-wise decomposition, collective communication, synchronization, and parallel matrix multiplication using MPI. Comparing sequential and distributed execution provides a practical way to study the effect of workload size and process count on parallel computing performance.
