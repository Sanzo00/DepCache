#Llama3.1-8b-instruct
#ent 10 limit 30 
#baseline
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning30.json --device 2
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning30.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning30.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning30.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning30.json --device 2
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning30.json --device 2

#ent 10 limit 60 
#baseline
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning60.json --device 2
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning60.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning60.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning60.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning60.json --device 2
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning60.json --device 2

#ent 20 limit 60 
#baseline
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent20_pruning60.json --device 2
python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent20_pruning60.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent20_pruning60.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent20_pruning60.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent20_pruning60.json --device 2
python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent20_pruning60.json --device 2


#Mistral-7B-instruct-v0.3
#ent 10 limit 30
#baseline
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30.json --device 2
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30.json --device 2
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30.json --device 2

#ent 10 limit 60 
#baseline
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning60.json --device 2
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning60.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning60.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning60.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning60.json --device 2
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning60.json --device 2

#ent 20 limit 60 
#baseline
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent20_pruning60.json --device 2
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent20_pruning60.json --device 2
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent20_pruning60.json --device 2
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent20_pruning60.json --device 2
#kv cache
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent20_pruning60.json --device 2
python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent20_pruning60.json --device 2


# Qwen2.5-32B-Instruct
#ent 10 limit 30 
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning30.json --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning30.json --device 0
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning30.json --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning30.json --device 0
#kv cache
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning30.json --device 0
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning30.json --device 0

#ent 10 limit 60
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning60.json --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning60.json --device 0
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning60.json --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning60.json --device 0
#kv cache
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning60.json --device 0
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning60.json --device 0

#ent 20 limit 60 
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent20_pruning60.json --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent20_pruning60.json --device 0
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent20_pruning60.json --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent20_pruning60.json --device 0
#kv cache
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/multihop_ent20_pruning60.json --device 0
python dep_generate.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/perf/Qwen2.5-32B-Instruct/rgb_ent20_pruning60.json --device 0
