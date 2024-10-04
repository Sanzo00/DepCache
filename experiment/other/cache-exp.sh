run_baseline() {
    python baseline.py --llm $1 --db rgb_llama2_70b --mode $2 > log/$1/baseline_$2_$1-$3.log
    echo "python baseline.py --llm $1 --db rgb_llama2_70b --mode $2 > log/$1/baseline_$2_$1-$3.log"


    mv log/baseline_$2_$1.json log/$1/baseline_$2_$1-$3.json
    echo "mv log/baseline_$2_$1.json log/$1/baseline_$2_$1-$3.json"
}


run_cache() {
    python cache-rgb.py --llm $1 --db rgb_llama2_70b --vec_similar $4 --mode $2 > log/$1/cache_$2_$1_$4-$3.log
    echo "python cache-rgb.py --llm $1 --db rgb_llama2_70b --vec_similar $4 --mode $2 > log/$1/cache_$2_$1_$4-$3.log"

    mv log/cache_$2_$1.json log/$1/cache_$2_$1_$4-$3.json
    echo "mv log/cache_$2_$1.json log/$1/cache_$2_$1_$4-$3.json"
}


# run_cache "llama2:70b" "vector_kg" "4" 1.0
# # run_baseline "llama2:70b" "vector_kg" "4"  
# run_cache "llama2:70b" "vector_kg" "5" 1.0
# run_cache "llama2:70b" "vector_kg" "6" 1.0

# run_baseline "llama2:13b" "kg" "1"  
# run_baseline "llama2:13b" "vector" "1"  
# run_baseline "llama2:13b" "vector_kg" "1"  
# run_cache "llama2:13b" "vector_kg" "1" 1.0

# run_baseline "command-r:35b" "kg" "1"  
# run_baseline "command-r:35b" "vector" "1"  
# run_baseline "command-r:35b" "vector_kg" "1"  
# run_cache "command-r:35b" "vector_kg" "1" 1.0

# run_baseline "gemma:7b-instruct" "kg" "1"  
# run_baseline "gemma:7b-instruct" "vector" "1"  
# run_baseline "gemma:7b-instruct" "vector_kg" "1"  
# run_cache "gemma:7b-instruct" "vector_kg" "1" 1.0
