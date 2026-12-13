#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${P7_PYTHON:-}" ]]; then
    py="$P7_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    py=".venv/bin/python"
elif [[ -x ../../software/p7o6-py311/bin/python ]]; then
    py="../../software/p7o6-py311/bin/python"
else
    py=python
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers="${P7_WORKERS:-8}"
run_python() { "$py" -E -B -u "$@"; }
evaluate() { run_python scripts/evaluate_residual.py --workers "$workers"; }
report() {
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    run_python scripts/compare_video.py
    run_python scripts/report_residual.py
}
case "${1:-help}" in
    all)
        run_python scripts/train_residual.py --workers "$workers"
        evaluate
        report
        ;;
    baseline) run_python scripts/residual_runs.py --workers "$workers" ;;
    evaluate) evaluate; report ;;
    report) report ;;
    check) run_python scripts/check_residual.py ;;
    replay)
        case "${2:-prior}" in
            check) ep="提交材料/episodes/prior" ;;
            prior|rl) ep="提交材料/episodes/$2" ;;
            *) echo "可选 check、prior、rl"; exit 2 ;;
        esac
        run_python scripts/replay.py --robot p7_i1_o6_bimanual --episode "$ep" --viewer-config configs/viewer_p7_course.yaml --port "${3:-8080}"
        ;;
    *) echo 'bash run.sh {all|baseline|check|evaluate|report|replay [check|prior|rl] [port]}'; exit 2 ;;
esac
