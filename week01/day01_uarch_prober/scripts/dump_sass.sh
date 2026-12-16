#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${PROJECT_DIR}/build/uarch_prober"
ARCH="${1:-sm_89}"

if [[ ! -x "${BIN}" ]]; then
  echo "Binary not found: ${BIN}"
  echo "Build first with: cmake -S ${PROJECT_DIR} -B ${PROJECT_DIR}/build && cmake --build ${PROJECT_DIR}/build -j"
  exit 1
fi

echo "=== Dumping SASS for pchase_latency_kernel (arch=${ARCH}) ==="
echo "Checkpoints to audit:"
echo "  1. Inner loop has genuine dependent LDG.E (no dead-code elimination)"
echo "  2. No unwanted loop unrolling hiding loop structure (#pragma unroll 1)"
echo "  3. Two CS2R SR_CLOCKLO instructions bracket ONLY the measurement loop"
echo "  4. A consumer of 'idx' waits on the LDG scoreboard BEFORE the second CS2R"
echo "========================================================================="

cuobjdump --dump-sass -arch "${ARCH}" "${BIN}" | awk '
  /Function : .*pchase_latency_kernel/ { printing=1 }
  printing { print }
  printing && /^[[:space:]]*\.{5,}/ { exit }
'
