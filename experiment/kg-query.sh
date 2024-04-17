run_baseline() {
    python baseline.py --llm $1 --db $4 --mode $2 > log/kg-query/baseline_$2_$1_$4-$3.log
    echo "python baseline.py --llm $1 --db $4 --mode $2 > log/kg-query/baseline_$2_$1_$4-$3.log\n"

    mv log/baseline_$2_$1.json log/kg-query/baseline_$2_$1_$4-$3.json
    echo "mv log/baseline_$2_$1.json log/kg-query/baseline_$2_$1_$4-$3.json\n"
}


run_cache() {
    python cache-rgb.py --llm $1 --db $5 --vec_similar $4 --mode $2 > log/kg-query/cache_$2_$1_$4_$5-$3.log
    echo "python cache-rgb.py --llm $1 --db $5 --vec_similar $4 --mode $2 > log/kg-query/cache_$2_$1_$4_$5-$3.log\n"

    mv log/cache_$2_$1.json log/kg-query/cache_$2_$1_$4_$5-$3.json
    echo "mv log/cache_$2_$1.json log/kg-query/cache_$2_$1_$4_$5-$3.json\n"
}


# run_cache "llama2:70b" "vector_kg" "4" 1.0
# run_cache "llama2:70b" "vector_kg" "5" 1.0

run_baseline "gemma:7b-instruct" "vector_kg" "1" rgb_llama2_70b 
run_cache "gemma:7b-instruct" "vector_kg" "1" 1.0 rgb_llama2_70b

run_baseline "gemma:7b-instruct" "vector_kg" "1" kelm_1m
run_cache "gemma:7b-instruct" "vector_kg" "1" 1.0 kelm_1m

run_baseline "gemma:7b-instruct" "vector_kg" "1" kelm_2m
run_cache "gemma:7b-instruct" "vector_kg" "1" 1.0 kelm_2m

# run_baseline "gemma:7b-instruct" "vector_kg" "1" kelm_5m
# run_cache "gemma:7b-instruct" "vector_kg" "1" 1.0 kelm_5m


run_baseline "llama2:13b" "vector_kg" "1" rgb_llama2_70b 
run_cache "llama2:13b" "vector_kg" "1" 1.0 rgb_llama2_70b

run_baseline "llama2:13b" "vector_kg" "1" kelm_1m
run_cache "llama2:13b" "vector_kg" "1" 1.0 kelm_1m

run_baseline "llama2:13b" "vector_kg" "1" kelm_2m
run_cache "llama2:13b" "vector_kg" "1" 1.0 kelm_2m




# run_baseline "gemma:7b-instruct" "kg" "1" kelm_1m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_2m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_5m 


# run_baseline "gemma:7b-instruct" "kg" "1" rgb_llama2_70b 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_1m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_2m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_5m 


# run_baseline "gemma:7b-instruct" "kg" "1" rgb_llama2_70b 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_1m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_2m 
# run_baseline "gemma:7b-instruct" "kg" "1" kelm_5m 


# run_baseline "llama2:13b" "kg" "1" rgb_llama2_70b 
# run_baseline "llama2:13b" "kg" "1" kelm_1m 
# run_baseline "llama2:13b" "kg" "1" kelm_2m 
# run_baseline "llama2:13b" "kg" "1" kelm_5m 


# 1m: 1441154
# 2m: 2813357
# 5m: 10283695