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

echo "=== Dumping SASS for pchase_* kernels (arch=${ARCH}) ==="
cuobjdump --dump-sass -arch "${ARCH}" "${BIN}" | awk '
  /Function : .*pchase_(single|dual)_chain_kernel/ { printing=1; print ""; print "-------------------------------------------------------------------------" }
  printing { print }
  printing && /^[[:space:]]*\.{5,}/ { printing=0 }
'
