#Llama-3-8b-instruct
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Meta-Llama-3-8B-Instruct_gpt300.json_0-300 --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit10_Meta-Llama-3-8B-Instruct_gpt.json --device 0
#baseline
python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Meta-Llama-3-8B-Instruct_gpt300.json_0-300 --device 0
python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit10_Meta-Llama-3-8B-Instruct_gpt.json --device 0


#Mistral-7B-instruct-v0.3
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0
#baseline
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0


# Qwen2.5-7B-Instruct
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-7B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-7B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0


# Qwen2.5-14B-Instruct
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-14B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-14B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-14B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-14B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0


# Qwen2.5-32B-Instruct
#dep_attn
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python dep_generate_nokvcache.py --model_name /home/hdd/model/Qwen2.5-32B-Instruct --input_file /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0
#baseline
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/rgb_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json_0-300 --device 0
python baseline.py --model /home/hdd/model/Qwen2.5-32B-Instruct --dataset /home/yangxb/rag-cache/Block-Attention/cache/test/multihop_ent10_limit30_Mistral-7B-Instruct-v0.3_gpt300.json --device 0
