#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/home/yujy/rag-cache/
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

DATASETS=(
    "multihop_llama3"
    "rgb_llama3"
)

REQUEST_RATES=(1 5 10 20)
DISTRIBUTIONS=("poisson" "uniform")

NUM_CLIENTS=10
OUTPUT_LENGTH=64
NUM_ROUNDS=1

echo -e "${GREEN}start - $(date)${NC}"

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

            echo -e "${GREEN}generate...${NC}"
            python test.py \
                --dataset "$dataset" \
                --request-rate "$rate" \
                --num-clients "$NUM_CLIENTS" \
                --output-length "$OUTPUT_LENGTH" \
                --num-rounds "$NUM_ROUNDS" \
                --distribution "$dist"

        done
    done
done

echo -e "\n${GREEN}succeed - $(date)${NC}"
