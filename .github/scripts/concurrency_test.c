/*
 * Calls multi-threaded OpenBLAS and LAPACKE functions from several threads at
 * the same time, like a Dart app does from several isolates.
 *
 * Usage: concurrency_test <dir> [callers] [iterations]
 *
 * <dir> must contain both libraries under their canonical names, see
 * smoke_test.c. Each of the [callers] threads (default 4) runs [iterations]
 * (default 20) rounds of the parallel LU (dgesv, sgesv), Cholesky (dpotrf),
 * and matrix multiplication (dgemm) drivers on 512x512 matrices, with at
 * least 4 OpenBLAS threads, and checks the results. A crash or hang is a
 * failure too, so run it with a timeout.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE lib_t;
static lib_t open_lib(const char *path) {
  return LoadLibraryExA(path, NULL,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
static void *sym(lib_t lib, const char *name) {
  return (void *)GetProcAddress(lib, name);
}
#define SEP "\\"
#define CBLAS_NAME "openblas.dll"
#define LAPACKE_NAME "lapacke.dll"
typedef HANDLE thread_t;
#else
#include <dlfcn.h>
#include <pthread.h>
typedef void *lib_t;
static lib_t open_lib(const char *path) {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static void *sym(lib_t lib, const char *name) { return dlsym(lib, name); }
#define SEP "/"
#ifdef __APPLE__
#define CBLAS_NAME "libopenblas.dylib"
#define LAPACKE_NAME "liblapacke.dylib"
#else
#define CBLAS_NAME "libopenblas.so"
#define LAPACKE_NAME "liblapacke.so"
#endif
typedef pthread_t thread_t;
#endif

#define N 512
#define ROW_MAJOR 101
#define NO_TRANS 111
#define LOWER 'L'

typedef void (*dgemm_fn)(int, int, int, int, int, int, double, const double *,
                         int, const double *, int, double, double *, int);
typedef int (*dgesv_fn)(int, int, int, double *, int, int *, double *, int);
typedef int (*sgesv_fn)(int, int, int, float *, int, int *, float *, int);
typedef int (*dpotrf_fn)(int, char, int, double *, int);
typedef void (*set_threads_fn)(int);
typedef int (*get_int_fn)(void);

static dgemm_fn dgemm;
static dgesv_fn dgesv;
static sgesv_fn sgesv;
static dpotrf_fn dpotrf;
static set_threads_fn set_threads;
static int iterations = 20;
static int num_threads;

/* A symmetric, diagonally dominant (so positive definite) matrix. */
static void fill(double *a) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      a[i * N + j] = 1.0 / (1 + abs(i - j)) + (i == j ? N : 0);
    }
  }
}

/* Returns the number of failed checks. */
static int run(void) {
  double *a = malloc(sizeof(double) * N * N);
  double *lu = malloc(sizeof(double) * N * N);
  double *c = malloc(sizeof(double) * N * N);
  float *a32 = malloc(sizeof(float) * N * N);
  double *x = malloc(sizeof(double) * N);
  float *x32 = malloc(sizeof(float) * N);
  int *ipiv = malloc(sizeof(int) * N);
  int failed = 0;
  fill(a);
  for (int it = 0; it < iterations && !failed; it++) {
    /* Like the Dart tests, which set the number of threads in each isolate. */
    set_threads(num_threads);
    /* Parallel LU: A x = 1, then check A x against 1. */
    memcpy(lu, a, sizeof(double) * N * N);
    for (int i = 0; i < N; i++) x[i] = 1;
    if (dgesv(ROW_MAJOR, N, 1, lu, N, ipiv, x, 1) != 0) failed++;
    double residual = 0;
    for (int i = 0; i < N; i++) {
      double sum = 0;
      for (int j = 0; j < N; j++) sum += a[i * N + j] * x[j];
      residual = fmax(residual, fabs(sum - 1));
    }
    if (!(residual < 1e-8)) failed++;

    for (int i = 0; i < N * N; i++) a32[i] = (float)a[i];
    for (int i = 0; i < N; i++) x32[i] = 1;
    if (sgesv(ROW_MAJOR, N, 1, a32, N, ipiv, x32, 1) != 0) failed++;
    for (int i = 0; i < N; i++) {
      if (!(fabs(x32[i] - x[i]) < 1e-4)) {
        failed++;
        break;
      }
    }

    /* Parallel Cholesky. */
    memcpy(lu, a, sizeof(double) * N * N);
    if (dpotrf(ROW_MAJOR, LOWER, N, lu, N) != 0) failed++;

    /* Parallel GEMM: the diagonal of A A. */
    dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, N, N, N, 1.0, a, N, a, N, 0.0, c, N);
    for (int i = 0; i < N; i += 37) {
      double sum = 0;
      for (int k = 0; k < N; k++) sum += a[i * N + k] * a[k * N + i];
      if (!(fabs(c[i * N + i] - sum) < 1e-6 * sum)) {
        failed++;
        break;
      }
    }
  }
  free(a);
  free(lu);
  free(c);
  free(a32);
  free(x);
  free(x32);
  free(ipiv);
  return failed;
}

#ifdef _WIN32
static DWORD WINAPI caller(LPVOID result) {
  *(int *)result = run();
  return 0;
}
#else
static void *caller(void *result) {
  *(int *)result = run();
  return NULL;
}
#endif

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <dir> [callers] [iterations]\n", argv[0]);
    return 2;
  }
  int callers = argc > 2 ? atoi(argv[2]) : 4;
  if (argc > 3) iterations = atoi(argv[3]);
  if (callers < 1 || callers > 64 || iterations < 1) return 2;

  char path[4096];
  snprintf(path, sizeof(path), "%s" SEP LAPACKE_NAME, argv[1]);
  lib_t lapacke = open_lib(path);
  snprintf(path, sizeof(path), "%s" SEP CBLAS_NAME, argv[1]);
  lib_t openblas = open_lib(path);
  if (!lapacke || !openblas) {
    fprintf(stderr, "failed to load the libraries from %s\n", argv[1]);
    return 1;
  }
  dgemm = (dgemm_fn)sym(openblas, "cblas_dgemm");
  dgesv = (dgesv_fn)sym(lapacke, "LAPACKE_dgesv");
  sgesv = (sgesv_fn)sym(lapacke, "LAPACKE_sgesv");
  dpotrf = (dpotrf_fn)sym(lapacke, "LAPACKE_dpotrf");
  set_threads = (set_threads_fn)sym(openblas, "openblas_set_num_threads");
  get_int_fn get_procs = (get_int_fn)sym(openblas, "openblas_get_num_procs");
  get_int_fn get_threads = (get_int_fn)sym(openblas, "openblas_get_num_threads");
  if (!dgemm || !dgesv || !sgesv || !dpotrf || !set_threads || !get_procs ||
      !get_threads) {
    fprintf(stderr, "missing symbols\n");
    return 1;
  }
  /* At least four threads, so OpenBLAS takes the parallel code paths also on
   * small machines. */
  int procs = get_procs();
  num_threads = procs > 4 ? procs : 4;
  set_threads(num_threads);
  printf("%d callers x %d iterations, %d OpenBLAS threads\n", callers,
         iterations, get_threads());
  fflush(stdout);

  thread_t threads[64];
  int results[64];
  for (int i = 0; i < callers; i++) {
    results[i] = -1;
#ifdef _WIN32
    /* Like the threads Dart runs isolates on. */
    threads[i] = CreateThread(NULL, 8 << 20, caller, &results[i], 0, NULL);
    if (!threads[i]) return 1;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8 << 20);
    if (pthread_create(&threads[i], &attr, caller, &results[i]) != 0) return 1;
    pthread_attr_destroy(&attr);
#endif
  }
  int failed = 0;
  for (int i = 0; i < callers; i++) {
#ifdef _WIN32
    WaitForSingleObject(threads[i], INFINITE);
    CloseHandle(threads[i]);
#else
    pthread_join(threads[i], NULL);
#endif
    if (results[i] != 0) {
      printf("FAIL: caller %d: %d failed checks\n", i, results[i]);
      failed++;
    }
  }
  if (failed) return 1;
  printf("PASS: %d concurrent callers\n", callers);
  return 0;
}
