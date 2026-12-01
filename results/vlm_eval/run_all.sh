#!/bin/bash
# qwen3.5:4b, 4가지 설정 (팀 비교 실험과 같은 사진 3장 · 케이스 5개 × 2회)
cd ~/project3
for setting in "gpu on" "gpu off" "cpu on" "cpu off"; do
  set -- $setting
  echo "=== $1 think $2"
  python3 tools/vlm_eval/vlm_case_eval.py qwen3.5:4b --device $1 --think $2 --repeats 2 \
      --output results/vlm_eval/qwen3.5-4b_$1_think-$2.json
  ollama stop qwen3.5:4b
  sleep 3
done
echo ALL_DONE
