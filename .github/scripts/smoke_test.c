/*
 * Smoke test for the prebuilt OpenBLAS + LAPACKE release artifacts.
 *
 * Usage: smoke_test <dir>
 *
 * <dir> must contain both libraries under their canonical names
 * (libopenblas.so + liblapacke.so, libopenblas.dylib + liblapacke.dylib, or
 * openblas.dll + lapacke.dll), exactly like the openblas Dart build hook
 * caches them. LAPACKE is loaded FIRST by absolute path so that its dependency
 * on the OpenBLAS library has to be resolved through the rpath / DLL search
 * path, then OpenBLAS is loaded and both are exercised numerically.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
typedef HMODULE lib_t;
static lib_t open_lib(const char *path) {
  /* Resolve dependencies from the DLL's own directory first. */
  return LoadLibraryExA(path, NULL,
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}
static void *sym(lib_t lib, const char *name) {
  return (void *)GetProcAddress(lib, name);
}
static void print_error(const char *what) {
  fprintf(stderr, "%s failed: Win32 error %lu\n", what,
          (unsigned long)GetLastError());
}
#define SEP "\\"
#define CBLAS_NAME "openblas.dll"
#define LAPACKE_NAME "lapacke.dll"
#else
#include <dlfcn.h>
#include <unistd.h>
typedef void *lib_t;
static lib_t open_lib(const char *path) {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static void *sym(lib_t lib, const char *name) { return dlsym(lib, name); }
static void print_error(const char *what) {
  fprintf(stderr, "%s failed: %s\n", what, dlerror());
}
#define SEP "/"
#ifdef __APPLE__
#define CBLAS_NAME "libopenblas.dylib"
#define LAPACKE_NAME "liblapacke.dylib"
#else
#define CBLAS_NAME "libopenblas.so"
#define LAPACKE_NAME "liblapacke.so"
#endif
#endif

typedef double (*ddot_fn)(int, const double *, int, const double *, int);
typedef void (*dgemm_fn)(int, int, int, int, int, int, double, const double *,
                         int, const double *, int, double, double *, int);
typedef int (*dgesv_fn)(int, int, int, double *, int, int *, double *, int);
typedef int (*sgelsd_fn)(int, int, int, int, float *, int, float *, int,
                         float *, float, int *);
typedef char *(*config_fn)(void);
typedef int (*nthreads_fn)(void);

static int failures = 0;

static void check(int ok, const char *what) {
  printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) failures++;
}

int main(int argc, char **argv) {
  char lapacke_path[4096];
  char cblas_path[4096];
  if (argc != 2) {
    fprintf(stderr, "usage: %s <dir>\n", argv[0]);
    return 2;
  }
  /* Unbuffered so progress is visible even if a check crashes. */
  setvbuf(stdout, NULL, _IONBF, 0);
  snprintf(lapacke_path, sizeof lapacke_path, "%s" SEP "%s", argv[1],
           LAPACKE_NAME);
  snprintf(cblas_path, sizeof cblas_path, "%s" SEP "%s", argv[1], CBLAS_NAME);

  lib_t lapacke = open_lib(lapacke_path);
  if (!lapacke) {
    print_error(lapacke_path);
    return 1;
  }
  lib_t cblas = open_lib(cblas_path);
  if (!cblas) {
    print_error(cblas_path);
    return 1;
  }

  ddot_fn ddot = (ddot_fn)sym(cblas, "cblas_ddot");
  dgemm_fn dgemm = (dgemm_fn)sym(cblas, "cblas_dgemm");
  config_fn config = (config_fn)sym(cblas, "openblas_get_config");
  config_fn corename = (config_fn)sym(cblas, "openblas_get_corename");
  nthreads_fn nthreads = (nthreads_fn)sym(cblas, "openblas_get_num_threads");
  dgesv_fn dgesv = (dgesv_fn)sym(lapacke, "LAPACKE_dgesv");
  sgelsd_fn sgelsd = (sgelsd_fn)sym(lapacke, "LAPACKE_sgelsd");
  check(ddot && dgemm && config && corename && nthreads && dgesv && sgelsd,
        "resolve cblas_ddot, cblas_dgemm, openblas_get_*, LAPACKE_dgesv, "
        "LAPACKE_sgelsd");
  if (failures) return 1;

  printf("openblas_get_config: %s\n", config());
  printf("openblas_get_corename: %s\n", corename());
  printf("openblas_get_num_threads: %d\n", nthreads());

  double x[4] = {1, 2, 3, 4};
  double y[4] = {5, 6, 7, 8};
  printf("calling cblas_ddot\n");
  check(ddot(4, x, 1, y, 1) == 70.0, "cblas_ddot([1..4],[5..8]) == 70");

  /* Row-major (101), no-trans (111): C = A(2x3) * B(3x2). */
  double a[6] = {1, 2, 3, 4, 5, 6};
  double b[6] = {7, 8, 9, 10, 11, 12};
  double c[4] = {0, 0, 0, 0};
  printf("calling cblas_dgemm (small)\n");
  dgemm(101, 111, 111, 2, 2, 3, 1.0, a, 3, b, 2, 0.0, c, 2);
  check(c[0] == 58 && c[1] == 64 && c[2] == 139 && c[3] == 154,
        "cblas_dgemm 2x3 * 3x2");

  /* Larger dgemm to exercise the optimized (possibly threaded) kernels. */
  enum { N = 256 };
  double *ma = malloc(sizeof(double) * N * N);
  double *mb = malloc(sizeof(double) * N * N);
  double *mc = malloc(sizeof(double) * N * N);
  for (int i = 0; i < N * N; i++) {
    ma[i] = (double)(i % 7) - 3.0;
    mb[i] = (double)(i % 5) - 2.0;
  }
  printf("calling cblas_dgemm (256)\n");
  dgemm(101, 111, 111, N, N, N, 1.0, ma, N, mb, N, 0.0, mc, N);
  int big_ok = 1;
  for (int i = 0; i < N && big_ok; i += 17) {
    for (int j = 0; j < N && big_ok; j += 13) {
      double ref = 0;
      for (int k = 0; k < N; k++) ref += ma[i * N + k] * mb[k * N + j];
      if (fabs(ref - mc[i * N + j]) > 1e-9) big_ok = 0;
    }
  }
  check(big_ok, "cblas_dgemm 256x256 matches naive reference");
  free(ma);
  free(mb);
  free(mc);

  /* Row-major (101) solve A x = b with known solution x = [1, 2, 3]. */
  double sa[9] = {4, 1, 2, 1, 5, 3, 2, 3, 6};
  double sb[3] = {4 * 1 + 1 * 2 + 2 * 3, 1 * 1 + 5 * 2 + 3 * 3,
                  2 * 1 + 3 * 2 + 6 * 3};
  int ipiv[3];
  printf("calling LAPACKE_dgesv\n");
  int info = dgesv(101, 3, 1, sa, 3, ipiv, sb, 1);
  check(info == 0 && fabs(sb[0] - 1) < 1e-12 && fabs(sb[1] - 2) < 1e-12 &&
            fabs(sb[2] - 3) < 1e-12,
        "LAPACKE_dgesv 3x3 solves to [1, 2, 3]");

  /* Least squares fit y = 2 t + 1 (row-major), while capturing stdout to
   * make sure the library itself never writes to it. */
  float la[8] = {0, 1, 1, 1, 2, 1, 3, 1};
  float lb[4] = {1, 3, 5, 7};
  float sv[2];
  int rank = 0;
  printf("calling LAPACKE_sgelsd\n");
  FILE *capture = tmpfile();
  fflush(stdout);
  int saved_stdout = dup(fileno(stdout));
  dup2(fileno(capture), fileno(stdout));
  info = sgelsd(101, 4, 2, 1, la, 2, lb, 1, sv, -1.0f, &rank);
  fflush(stdout);
  dup2(saved_stdout, fileno(stdout));
  fseek(capture, 0, SEEK_END);
  long captured = ftell(capture);
  fclose(capture);
  check(info == 0 && rank == 2 && fabsf(lb[0] - 2) < 1e-4f &&
            fabsf(lb[1] - 1) < 1e-4f,
        "LAPACKE_sgelsd least squares fit gives slope 2, intercept 1");
  check(captured == 0, "library writes nothing to stdout");

  if (failures) {
    printf("%d check(s) failed\n", failures);
    return 1;
  }
  printf("All smoke checks passed.\n");
  return 0;
}
