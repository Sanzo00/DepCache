# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector > llama2-13b-kg_vector.log

# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector --similar 0.9 > llama2-13b_kg_vector_similar-0.9-2.log

# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector --similar 0.8 > llama2-13b_kg_vector_similar-0.8.log

# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector --similar 0.7 > llama2-13b_kg_vector_similar-0.7-2.log

# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector --similar 0.6 > llama2-13b_kg_vector_similar-0.6-2.log

# python cache-rgb.py --db rgb --llm llama2:13b --mode kg_vector --similar 0.5 > llama2-13b_kg_vector_similar-0.5-2.log


# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector >> vicuna-13b-kg_vector.log

# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.9 >> vicuna-13b_kg_vector_similar-0.9.log

# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.8 >> vicuna-13b_kg_vector_similar-0.8.log

# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.7 >> vicuna-13b_kg_vector_similar-0.7.log

# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.6 >> vicuna-13b_kg_vector_similar-0.6.log

# python cache-rgb.py --db rgb --llm vicuna:13b --mode kg_vector --similar 0.5 >> vicuna-13b_kg_vector_similar-0.5.log



# kg
python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode kg > log/baseline_kg_llama2:70b-3.log  
mv ~/rag-cache/experiment/log/baseline_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_kg_llama2:70b-3.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode kg > log/baseline_kg_llama2:70b-4.log  
mv ~/rag-cache/experiment/log/baseline_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_kg_llama2:70b-4.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode kg > log/baseline_kg_llama2:70b-5.log  
mv ~/rag-cache/experiment/log/baseline_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_kg_llama2:70b-5.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode kg > log/baseline_kg_llama2:70b-6.log  
mv ~/rag-cache/experiment/log/baseline_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_kg_llama2:70b-6.json



# vector
python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector > log/baseline_vector_llama2:70b-3.log
mv ~/rag-cache/experiment/log/baseline_vector_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_llama2:70b-3.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector > log/baseline_vector_llama2:70b-4.log
mv ~/rag-cache/experiment/log/baseline_vector_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_llama2:70b-4.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector > log/baseline_vector_llama2:70b-5.log
mv ~/rag-cache/experiment/log/baseline_vector_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_llama2:70b-5.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector > log/baseline_vector_llama2:70b-6.log
mv ~/rag-cache/experiment/log/baseline_vector_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_llama2:70b-6.json



# vector_kg
python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector_kg > log/baseline_vector_kg_llama2:70b-2.log
mv ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b-2.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector_kg > log/baseline_vector_kg_llama2:70b-3.log
mv ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b-3.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector_kg > log/baseline_vector_kg_llama2:70b-4.log
mv ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b-4.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector_kg > log/baseline_vector_kg_llama2:70b-5.log
mv ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b-5.json

python baseline.py  --llm llama2:70b --db rgb_llama2_70b --mode vector_kg > log/baseline_vector_kg_llama2:70b-6.log
mv ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b.json ~/rag-cache/experiment/log/baseline_vector_kg_llama2:70b-6.json

