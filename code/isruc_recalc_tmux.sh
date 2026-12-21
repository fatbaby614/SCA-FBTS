#!/usr/bin/env bash
# ISRUC 重算（loader 已改为原生 200 Hz 带通后重采样到 100 Hz）
# + ISRUC/DREAMS 留出预测混淆矩阵（generate_hypnogram_oof --dataset）。
# 工作站启动方式:
#   tmux new -s isruc_recalc -d 'bash /mnt/data1/home/tanhuang/code/EEG_code/Sleep-algorithms/code/isruc_recalc_tmux.sh'
# 查看进度: tmux attach -t isruc_recalc   (或 tail -f results/logs/isruc_recalc_*/summary.txt)
set -uo pipefail
BASE=/mnt/data1/home/tanhuang/code/EEG_code/Sleep-algorithms
cd "$BASE/code" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

ISRUC=/mnt/data1/home/tanhuang/datasets/ISRUC-SLEEP
DREAMS=/mnt/data1/home/tanhuang/datasets/DREAMS/DatabasePatients

LOGDIR="$BASE/results/logs/isruc_recalc_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
SUMMARY="$LOGDIR/summary.txt"
: > "$SUMMARY"

declare -A RC
run() {
  local name="$1"; shift
  echo "[$name] START $(date '+%F %T')  cmd: $*" | tee -a "$SUMMARY"
  "$@" > "$LOGDIR/$name.log" 2>&1
  RC[$name]=$?
  echo "[$name] EXIT=${RC[$name]} $(date '+%F %T')  log=$LOGDIR/$name.log" | tee -a "$SUMMARY"
}

# 1) ISRUC 库内主评估：7 算法、subject-wise 5-fold CV
#    产出 summary / per-stage F1 / subject-level CSV（论文表 main-isruc、stage-isruc）
run step10_isruc python run_all_experiments.py --step 10 --isruc-path "$ISRUC"

# 2) ISRUC 受试者级 Wilcoxon/Friedman 显著性（依赖 step 10 的 subjects CSV）
if [ "${RC[step10_isruc]}" -eq 0 ]; then
  run sig_isruc python generate_significance_tests.py \
        --results-dir "$BASE/results/isruc" \
        --output-dir "$BASE/results/common/generated_tables/isruc"
else
  echo "[sig_isruc] SKIPPED (step10 failed)" | tee -a "$SUMMARY"
fi

# 3) 导联消融 ISRUC 部分（论文 channels 表 ISRUC 行）
run step6_channel_ablation python run_all_experiments.py --step 6 --isruc-path "$ISRUC"

# 4) ISRUC OOF 混淆矩阵（SCA-FBTS；与论文评估相同 1~40、6 导联、subject-wise CV）
run oof_isruc python generate_hypnogram_oof.py --dataset isruc \
      --data-path "$ISRUC" --subjects 1~40 --select-n-channels 6

# 5) DREAMS OOF 混淆矩阵（SCA-FBTS；27 patients、FP1/CZ 2 导联）
run oof_dreams python generate_hypnogram_oof.py --dataset dreams \
      --data-path "$DREAMS" --subjects 0~26

# 6) 汇总所有数据集的 OOF 混淆矩阵 JSON（含与 tex 表 3 的 SCA-FBTS 核对）
run oof_confusion python compute_oof_confusion.py

echo "==== ALL DONE $(date '+%F %T') ====" | tee -a "$SUMMARY"
cat "$SUMMARY"
