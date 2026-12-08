#!/usr/bin/env bash
# Downloads the pinned upstream OpenBLAS source release and verifies its
# SHA-256 before extracting it.
#
# Usage: fetch_openblas.sh <dest-dir>
# Environment: OPENBLAS_VERSION, OPENBLAS_SHA256 (set by the workflow).
set -euo pipefail

dest="$1"
: "${OPENBLAS_VERSION:?OPENBLAS_VERSION must be set}"
: "${OPENBLAS_SHA256:?OPENBLAS_SHA256 must be set}"

tarball="OpenBLAS-${OPENBLAS_VERSION}.tar.gz"
url="https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/${tarball}"

curl -fsSL --retry 5 --retry-delay 5 -o "$tarball" "$url"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tarball" | awk '{print $1}')"
else
  actual="$(shasum -a 256 "$tarball" | awk '{print $1}')"
fi
if [[ "$actual" != "$OPENBLAS_SHA256" ]]; then
  echo "SHA-256 mismatch for ${tarball}: expected ${OPENBLAS_SHA256}, got ${actual}" >&2
  exit 1
fi
echo "Verified ${tarball} (sha256 ${actual})"

rm -rf "$dest"
mkdir -p "$dest"
tar -xzf "$tarball" -C "$dest" --strip-components=1
rm -f "$tarball"

# OpenBLAS 0.3.34 ships leftover debug output in the C translation of SGELSD
# (lapack-netlib/SRC/sgelsd.c, used with C_LAPACK=1): every call writes
# "start of SGELSD" etc. to stdout. Replace those statements with no-ops
# (`;` keeps any unbraced if-bodies valid) and verify none remain.
sgelsd="$dest/lapack-netlib/SRC/sgelsd.c"
if grep -q '^[[:space:]]*fprintf(stdout' "$sgelsd"; then
  sed -i.orig -E 's/^([[:space:]]*)fprintf\(stdout,.*\);[[:space:]]*$/\1;/' "$sgelsd"
  rm -f "$sgelsd.orig"
  if grep -n '^[[:space:]]*fprintf(stdout' "$sgelsd"; then
    echo "failed to remove debug output from $sgelsd" >&2
    exit 1
  fi
  echo "Removed stray SGELSD debug output from $sgelsd"
fi

# OpenBLAS 0.3.34 emits `.subsections_via_symbols` in x86/x86_64 Darwin
# assembly while using ELF-style `.L*` local labels, which Apple's ld-prime
# treats as subsection boundaries and deduplicates/prunes (upstream issue
# #6089), causing cblas_dgemm crashes and wrong cblas_sasum results on macOS
# x86_64. Match common_arm64.h by leaving EPILOGUE empty on Darwin.
for hdr in "$dest/common_x86_64.h" "$dest/common_x86.h"; do
  if [[ -f "$hdr" ]] && grep -q 'subsections_via_symbols' "$hdr"; then
    sed -i.orig -E 's/^([[:space:]]*#define[[:space:]]+EPILOGUE)[[:space:]]+\.subsections_via_symbols[[:space:]]*$/\1/' "$hdr"
    rm -f "${hdr}.orig"
    if grep -n 'subsections_via_symbols' "$hdr"; then
      echo "failed to remove .subsections_via_symbols from $hdr" >&2
      exit 1
    fi
    echo "Removed .subsections_via_symbols from $hdr"
  fi
done
if [[ -f "$dest/cpuid.S" ]] && grep -q 'subsections_via_symbols' "$dest/cpuid.S"; then
  sed -i.orig -E '/^[[:space:]]*\.subsections_via_symbols[[:space:]]*$/d' "$dest/cpuid.S"
  rm -f "$dest/cpuid.S.orig"
  echo "Removed .subsections_via_symbols from $dest/cpuid.S"
fi

# OpenBLAS registers pthread_atfork(blas_thread_shutdown, ...), so every fork
# shuts down and joins its thread pool. A Dart app forks whenever it starts a
# process, from any isolate, and if another isolate is inside a
# multi-threaded BLAS/LAPACK call at that moment, that call spins forever on
# the vanished worker threads. Instead, leave the pool of the parent alone and
# only mark it as unavailable in the child, so that a child which uses OpenBLAS
# (Dart's never do, they exec) starts a new pool. This is what Windows and
# Android builds do already, minus the reset, as they register no handler.
memory="$dest/driver/others/memory.c"
reset_block='#if !((defined(OS_WINDOWS) \&\& !defined(OS_CYGWIN_NT)) || defined(OS_ANDROID)) \&\& defined(SMP_SERVER)\
static void openblas_dart_fork_child(void) {\
  blas_server_avail = 0;\
CHILD_EXTRA}\
#endif\
'
before="$(grep -c 'BLASFUNC(blas_thread_shutdown), NULL' "$memory" || true)"
if [[ "$before" -ne 2 ]]; then
  echo "expected 2 fork handlers in $memory, found $before" >&2
  exit 1
fi
perl -0pi -e '
  my $block = q{'"$reset_block"'};
  $block =~ s/\\\n/\n/g;
  $block =~ s/\\&/&/g;
  my $n = 0;
  s{^(void openblas_fork_handler\(void\)\n)}{
    my $line = $1;
    my $b = $block;
    # The first handler (USE_TLS allocator) also re-initializes the memory
    # pool in the child.
    my $extra = ++$n == 1 ? "  blas_memory_init();\n" : "";
    $b =~ s/CHILD_EXTRA/$extra/;
    $b . $line
  }gme;
  s{pthread_atfork \(\(void \(\*\)\(void\)\) BLASFUNC\(blas_thread_shutdown\), NULL, (?:blas_memory_init|NULL)\)}{pthread_atfork (NULL, NULL, openblas_dart_fork_child)}g;
' "$memory"
if grep -q 'BLASFUNC(blas_thread_shutdown), NULL' "$memory" ||
  [[ "$(grep -c 'pthread_atfork (NULL, NULL, openblas_dart_fork_child)' "$memory")" -ne 2 ]] ||
  [[ "$(grep -c '^static void openblas_dart_fork_child' "$memory")" -ne 2 ]]; then
  echo "failed to patch the fork handlers in $memory" >&2
  exit 1
fi
echo "Patched the fork handlers in $memory"

# The Windows thread server (blas_server_win32.c) has one job queue for all
# threads which call OpenBLAS, and multi-threaded calls from several of them
# at the same time crash with an access violation (x64) or hang (arm64), for
# example when several Dart isolates call it at once. NUM_PARALLEL does not
# help, as only the OpenMP server uses it. Instead, let only one calling thread
# at a time use the thread pool: a thread enters a process-wide critical
# section in exec_blas_async, and leaves it in the matching
# exec_blas_async_wait. Other callers wait for their turn, like the level 3
# BLAS drivers already do on every platform (level3_thread_lock.c). Critical
# sections are recursive, so nested calls from the same thread work.
server="$dest/driver/others/blas_server_win32.c"
perl -0pi -e '
  my $helpers = <<"EOC";
static CRITICAL_SECTION openblas_dart_caller_lock;
static INIT_ONCE openblas_dart_caller_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK openblas_dart_caller_init(PINIT_ONCE once, PVOID param,
                                               PVOID *context) {
  InitializeCriticalSection(&openblas_dart_caller_lock);
  return TRUE;
}

static void openblas_dart_caller_enter(void) {
  InitOnceExecuteOnce(&openblas_dart_caller_once, openblas_dart_caller_init,
                      NULL, NULL);
  EnterCriticalSection(&openblas_dart_caller_lock);
}

EOC
  my $n = 0;
  $n += s{^(int exec_blas_async\(BLASLONG pos, blas_queue_t \*queue\)\{\r?\n)}{$helpers$1  openblas_dart_caller_enter();\n}m;
  $n += s{(Completely Done\.\\n\\n"\);\r?\n#endif\r?\n)}{$1\n  LeaveCriticalSection(&openblas_dart_caller_lock);\n}s;
  die "patched $n of 2 places\n" unless $n == 2;
' "$server"
if [[ "$(grep -c 'openblas_dart_caller' "$server")" -ne 9 ]]; then
  echo "failed to patch the thread server in $server" >&2
  exit 1
fi
echo "Patched the thread server in $server"
