#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/home/yujy/rag-cache/
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
PURPLE='\033[0;35m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 设置默认参数
MODEL_PATH="/home/hdd/model/Meta-Llama-3-8B-Instruct"
LOG_FILE="wo_radix_cache.log"

# 测试的请求速率
REQUEST_RATES=(1 5 10 20)

# 固定参数
DATASET="multihop_llama3"
DISTRIBUTION="poisson"
NUM_CLIENTS=10
OUTPUT_LENGTH=64
NUM_ROUNDS=1

# 解析命令行参数
while [[ $# -gt 0 ]]; do
  case $1 in
    --model)
      MODEL_PATH="$2"
      shift 2
      ;;
    --num-clients)
      NUM_CLIENTS="$2"
      shift 2
      ;;
    --output-length)
      OUTPUT_LENGTH="$2"
      shift 2
      ;;
    --num-rounds)
      NUM_ROUNDS="$2"
      shift 2
      ;;
    --log-file)
      LOG_FILE="$2"
      shift 2
      ;;
    *)
      echo -e "${RED}未知参数: $1${NC}"
      exit 1
      ;;
  esac
done

echo -e "${GREEN}start - $(date)${NC}"

# 清空日志文件
> "$LOG_FILE"
echo -e "# Performance Benchmark Results" > "$LOG_FILE"
echo -e "# Dataset: $DATASET, Distribution: $DISTRIBUTION\n" >> "$LOG_FILE"

# 运行Base Attention测试并记录到日志
echo -e "\n${PURPLE}================================================================${NC}"
echo -e "${PURPLE}Running Base Attention tests for multihop_llama3 with poisson distribution${NC}"
echo -e "${PURPLE}================================================================${NC}"

for rate in "${REQUEST_RATES[@]}"; do
    echo -e "\n${YELLOW}>> request-rate: $rate request-rate/second${NC}"

    echo -e "${GREEN}Running Base Attention benchmark...${NC}"
    python test.py \
        --model "$MODEL_PATH" \
        --dataset "$DATASET" \
        --request-rate "$rate" \
        --num-clients "$NUM_CLIENTS" \
        --output-length "$OUTPUT_LENGTH" \
        --num-rounds "$NUM_ROUNDS" \
        --distribution "$DISTRIBUTION" \
        --log-file "$LOG_FILE"

    # 给GPU一些恢复时间
    sleep 5
done

echo -e "\n${GREEN}succeed - $(date)${NC}"
echo -e "Results saved to $LOG_FILE"
