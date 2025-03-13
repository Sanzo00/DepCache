#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/home/yujy/rag-cache/
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
PURPLE='\033[0;35m'
RED='\033[0;31m'
NC='\033[0m'

# 设置默认参数
MODEL_PATH="/home/hdd/model/Meta-Llama-3-8B-Instruct"
DATASETS=(
    "multihop_llama3"
    "rgb_llama3"
)
REQUEST_RATES=(1 5 10 20)
DISTRIBUTIONS=("poisson" "uniform")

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
    *)
      echo -e "${RED}未知参数: $1${NC}"
      exit 1
      ;;
  esac
done

echo -e "${GREEN}start - $(date)${NC}"

# 先运行所有组合的基础注意力测试
echo -e "\n${PURPLE}================================================================${NC}"
echo -e "${PURPLE}Running all tests with Base Attention${NC}"
echo -e "${PURPLE}================================================================${NC}"

for dist in "${DISTRIBUTIONS[@]}"; do
    echo -e "\n${PURPLE}============================================${NC}"
    echo -e "${PURPLE}testing distribution: $dist${NC}"
    echo -e "${PURPLE}============================================${NC}"

    for dataset in "${DATASETS[@]}"; do
        echo -e "\n${BLUE}=======================================${NC}"
        echo -e "${BLUE}test dataset: $dataset${NC}"
        echo -e "${BLUE}=======================================${NC}"

        for rate in "${REQUEST_RATES[@]}"; do
            echo -e "\n${YELLOW}>> request-rate: $rate request-rate/second${NC}"

            echo -e "${GREEN}Running Base Attention benchmark...${NC}"
            python test.py \
                --model "$MODEL_PATH" \
                --dataset "$dataset" \
                --request-rate "$rate" \
                --num-clients "$NUM_CLIENTS" \
                --output-length "$OUTPUT_LENGTH" \
                --num-rounds "$NUM_ROUNDS" \
                --distribution "$dist"

            # 给GPU一些恢复时间
            sleep 5
        done
    done
done

# 等待一段时间确保GPU内存完全释放
echo -e "\n${PURPLE}Waiting for GPU memory to clear...${NC}"
sleep 30

# 然后运行所有组合的依赖注意力测试
echo -e "\n${PURPLE}================================================================${NC}"
echo -e "${PURPLE}Running all tests with Dependency Attention${NC}"
echo -e "${PURPLE}================================================================${NC}"

for dist in "${DISTRIBUTIONS[@]}"; do
    echo -e "\n${PURPLE}============================================${NC}"
    echo -e "${PURPLE}testing distribution: $dist${NC}"
    echo -e "${PURPLE}============================================${NC}"

    for dataset in "${DATASETS[@]}"; do
        echo -e "\n${BLUE}=======================================${NC}"
        echo -e "${BLUE}test dataset: $dataset${NC}"
        echo -e "${BLUE}=======================================${NC}"

        for rate in "${REQUEST_RATES[@]}"; do
            echo -e "\n${YELLOW}>> request-rate: $rate request-rate/second${NC}"

            echo -e "${GREEN}Running Dependency Attention benchmark...${NC}"
            python test.py \
                --model "$MODEL_PATH" \
                --dataset "$dataset" \
                --request-rate "$rate" \
                --num-clients "$NUM_CLIENTS" \
                --output-length "$OUTPUT_LENGTH" \
                --num-rounds "$NUM_ROUNDS" \
                --distribution "$dist" \
                --use-depattn

            # 给GPU一些恢复时间
            sleep 5
        done
    done
done

echo -e "\n${GREEN}succeed - $(date)${NC}"
