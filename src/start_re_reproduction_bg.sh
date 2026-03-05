#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yining_yang/NLP/acm_bcb_ner_er-20260227T192335Z-1-001"
VENV="${ROOT}/prompt_clinic/bin/activate"
RUNNER="${ROOT}/acm_bcb_ner_er/src/run_re_table2_reproduction.sh"
LOG_DIR="${ROOT}/acm_bcb_ner_er/outputs/re_table2"
LOG_FILE="${LOG_DIR}/run_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${LOG_DIR}/run.pid"



mkdir -p "${LOG_DIR}"

nohup bash -lc "source '${VENV}' && bash '${RUNNER}'" > "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"

echo "Started background run"
echo "PID: $(cat "${PID_FILE}")"
echo "Log: ${LOG_FILE}"
