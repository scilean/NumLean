#!/bin/sh
# The tuning data of one machine: runs the host tuner and the performance table of the host tensor algebra with
# the default tables, with the tuned tables and against OpenBLAS, and writes everything into
# `Benchmarks/Tuning/machines/<cpu>/` (`Benchmarks/Tuning/README.md` says what the files are and how to send them).
#
# Usage: Benchmarks/Tuning/collect.sh [--no-tune] [--no-blas] [REPS]
#   REPS        the measurements per row of the table, the best is kept (default 5)
#   --no-tune   keep the `tuning-v1.txt` that the machine directory already has (do not run the tuner again)
#   --no-blas   skip OpenBLAS (no `libopenblas` on the machine)
# Environment: CORE (the core everything is pinned to, default 3).
#
# Nothing is written into the cache of the user (`~/.cache/numlean`): the tuner writes into the machine directory and
# the tuned run reads that file (`NUMLEAN_TUNING_HOST=<file>`). Run it on an idle machine on mains power; it takes
# about 30 minutes (the tuner about a minute or two, each pass of the table about ten).
set -e
cd "$(dirname "$0")/../.."
CORE="${CORE:-3}"
REPS=5
TUNE=1
BLAS=1
for a in "$@"; do
  case "$a" in
    --no-tune) TUNE=0 ;;
    --no-blas) BLAS=0 ;;
    *) REPS="$a" ;;
  esac
done

# the device name as `Host.Tuning.device` finds it, made safe as `Tuning.sanitize` does
CPU="$(sed -n 's/^model name[^:]*: *//p' /proc/cpuinfo | head -1)"
[ -n "$CPU" ] || CPU=cpu
SAFE="$(printf '%s' "$CPU" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//; s/[^A-Za-z0-9._-]/_/g')"
DIR="Benchmarks/Tuning/machines/$SAFE"
mkdir -p "$DIR"
echo "collect.sh: $CPU -> $DIR" >&2

lake build numleanTune hostTableBench >&2
BIN=.lake/build/bin
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

LOAD0="$(cut -d' ' -f1-3 /proc/loadavg)"
if [ "$TUNE" = 1 ]; then
  T0=$(date +%s)
  NUMLEAN_TUNE_RAW="$(pwd)/$DIR/tune-raw.txt" taskset -c "$CORE" "$BIN/numleanTune" --out "$TMP" host >&2
  echo "$(( $(date +%s) - T0 ))" > "$TMP/tune-seconds"
  cp "$TMP"/host/*/tuning-v1.txt "$DIR/tuning-v1.txt"
fi
[ -e "$DIR/tuning-v1.txt" ] || { echo "collect.sh: no $DIR/tuning-v1.txt (run without --no-tune)" >&2; exit 1; }
TUNED="$(pwd)/$DIR/tuning-v1.txt"

# The two tables operation by operation, one right after the other, so that both see the same state of the machine
# (two whole passes are ten minutes apart, and on a laptop the clock and the load change in between).
: > "$DIR/table-default.txt"
: > "$DIR/table-tuned.txt"
for op in sum dot axpy axpySelf scal mul gemv gemvNew ger gemm gemmNew; do
  echo "collect.sh: $op: the default tables (generic, compiled, auto), then the tuned tables (auto)" >&2
  NUMLEAN_TUNING_HOST=default taskset -c "$CORE" "$BIN/hostTableBench" "$REPS" "op=$op" impl=generic,compiled,auto \
    >> "$DIR/table-default.txt" 2>> "$TMP/default.log"
  NUMLEAN_TUNING_HOST="$TUNED" taskset -c "$CORE" "$BIN/hostTableBench" "$REPS" "op=$op" impl=auto \
    >> "$DIR/table-tuned.txt" 2>> "$TMP/tuned.log"
done
BLASINFO="not measured"
if [ "$BLAS" = 1 ]; then
  echo "collect.sh: OpenBLAS" >&2
  FLAGS="$(pkg-config --cflags --libs openblas 2>/dev/null || echo -lopenblas)"
  # shellcheck disable=SC2086
  cc -O2 Benchmarks/Kernel/Host/TableOpenBLAS.c $FLAGS -o "$TMP/tableOpenBLAS"
  OPENBLAS_NUM_THREADS=1 taskset -c "$CORE" "$TMP/tableOpenBLAS" "$REPS" > "$DIR/table-openblas.txt" 2> "$TMP/blas.log"
  BLASINFO="$(sed -n 's/^# \(OpenBLAS.*\)$/\1/p' "$TMP/blas.log" | head -1)"
fi
LOAD1="$(cut -d' ' -f1-3 /proc/loadavg)"

flags() { grep -o -w -E "$1" /proc/cpuinfo | sort -u | tr '\n' ' '; }
# whether a logical CPU is in a list such as `0-11,16` (the format of /sys/devices/cpu_core/cpus)
inlist() { echo "$2" | tr ',' '\n' | awk -F- -v c="$1" '{ hi = ($2 == "") ? $1 : $2; if (c >= $1 && c <= hi) f = 1 } END { exit !f }'; }
# the type of a core on a hybrid CPU (Intel: performance or efficiency; Linux names them cpu_core and cpu_atom)
coretype() {
  if [ -r /sys/devices/cpu_core/cpus ] && inlist "$1" "$(cat /sys/devices/cpu_core/cpus)"; then echo "performance core (hybrid CPU: P-cores $(cat /sys/devices/cpu_core/cpus), E-cores $(cat /sys/devices/cpu_atom/cpus 2>/dev/null))"
  elif [ -r /sys/devices/cpu_atom/cpus ] && inlist "$1" "$(cat /sys/devices/cpu_atom/cpus)"; then echo "**efficiency core** (hybrid CPU: P-cores $(cat /sys/devices/cpu_core/cpus 2>/dev/null), E-cores $(cat /sys/devices/cpu_atom/cpus)): pin to a P-core with CORE=…"
  else echo "not a hybrid CPU"; fi
}
{
  echo "# $CPU"
  echo
  echo "* Collected $(date -u '+%Y-%m-%d %H:%M UTC') by \`Benchmarks/Tuning/collect.sh $*\`, NumLean commit \`$(git rev-parse --short HEAD)\`$(git diff --quiet HEAD -- lakefile.lean NumLean Tools Benchmarks/Kernel || echo ' (with local changes)')."
  echo "* CPU: $CPU; $(nproc) hardware threads; vector flags: $(flags 'sse4_2|avx|avx2|fma|avx512f|avx512vl|avx512bw|avx512dq|neon|asimd|sve')"
  echo "* Caches: L1d $(lscpu 2>/dev/null | sed -n 's/^L1d cache:[[:space:]]*//p'), L2 $(lscpu 2>/dev/null | sed -n 's/^L2 cache:[[:space:]]*//p'), L3 $(lscpu 2>/dev/null | sed -n 's/^L3 cache:[[:space:]]*//p')."
  echo "* OS: $(uname -sr); $( [ -r /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor ] && echo "governor of core $CORE: $(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_governor)" || echo 'governor unknown'); power: $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 | sed 's/1/mains/; s/0/battery/' || echo unknown)."
  echo "* Pinned to core $CORE (\`taskset -c $CORE\`), one thread; best of $REPS measurements per row; the default and the tuned tables measured one operation after the other."
  echo "* The pinned core: $(coretype "$CORE"); max clock $(awk '{printf "%.2f GHz", $1 / 1e6}' "/sys/devices/system/cpu/cpu$CORE/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo unknown); sibling threads $(cat "/sys/devices/system/cpu/cpu$CORE/topology/thread_siblings_list" 2>/dev/null || echo unknown)."
  echo "* Kernel builds: $(grep -q -w avx512f /proc/cpuinfo && echo 'the CPU has `avx512f`: the kernels with a second build for it (`@[kernel_extern (wide := "avx512f")]`, the AVX-512 GEMM tiles) run that build' || echo 'no `avx512f`: every kernel runs its baseline build (256-bit vectors at most)')."
  echo "* Lean: $(lake env lean --version | sed 's/^Lean (version \([^,]*\),.*/\1/'); leanc: $(lake env leanc --version 2>/dev/null | head -1 | sed 's/ (.*//'); \`moreLeancArgs\`: \`$(sed -n 's/.*moreLeancArgs := #\[\(.*\)\].*/\1/p' lakefile.lean | head -1)\`."
  echo "* OpenBLAS: $BLASINFO."
  [ -e "$TMP/tune-seconds" ] && echo "* The tuner took $(cat "$TMP/tune-seconds") s."
  echo "* Load average (1, 5, 15 min) at the start: $LOAD0; at the end: $LOAD1."
} > "$DIR/info.md"

python3 -I Benchmarks/Tuning/compare.py summary "$DIR" > "$DIR/summary.md"
echo "collect.sh: wrote $DIR (info.md, summary.md, tuning-v1.txt, tune-raw.txt, table-*.txt)" >&2
