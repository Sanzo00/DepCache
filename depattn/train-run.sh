# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 0 &
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 20 --pruning 60 --device 2 &

# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 60 --device 0 &
# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset rgb  --ent 10 --pruning 30 --device 2 &

# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset rgb  --ent 10 --pruning 60 --device 2 &
# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset rgb  --ent 20 --pruning 60 --device 0 &

# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset multihop  --ent 10 --pruning 30 --device 2 &
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset multihop  --ent 10 --pruning 60 --device 0 &

# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset multihop  --ent 20 --pruning 60 --device 2 &

# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset multihop  --ent 10 --pruning 30 --device 0 &

# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset multihop  --ent 10 --pruning 60 --device 2 &

# python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --dataset multihop  --ent 20 --pruning 60 --device 0 &



# python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset rgb  --ent 10 --pruning 30 --device 0 &
# python baseline.py --model /home/hdd/model/Llama3.1-8B-Instruct-hf --dataset multihop  --ent 20 --pruning 60 --device 1 &


# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 0 &
# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset rgb  --ent 10 --pruning 60 --device 1 &
# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset rgb  --ent 20 --pruning 60 --device 2 &

# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset multihop  --ent 10 --pruning 30 --device 0 &
# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset multihop  --ent 10 --pruning 60 --device 1 &
# python baseline.py --model /home/hdd/model/Qwen2.5-7B-Instruct --dataset multihop  --ent 20 --pruning 60 --device 2 &


# python dep_generate.py --model_name ./model/Mistral-7B-Instruct-v0.3-2024-12-15_09-34-08/checkpoint-187  --input_file ./cache/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30_gpt.json_0-200 --device 0 &


# python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3  --input_file ./cache/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30_gpt.json_0-200 --device 2 &


# python dep_generate.py --model_name ./model/Mistral-7B-Instruct-v0.3-2024-12-15_09-34-08/checkpoint-187  --input_file ./cache/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30_gpt.json_0-300 --device 0 &


# python dep_generate.py --model_name /home/hdd/model/Mistral-7B-Instruct-v0.3  --input_file ./cache/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30_gpt.json_0-300 --device 2 &


# multihop llama3.1
# python dep_generate.py --model_name ./model/Llama3.1-8B-Instruct-hf-2024-12-14_18-36-52/checkpoint-187 --input_file ./cache/Meta-Llama-3-8B-Instruct/multihop_ent10_pruning30_gpt.json_0-200 --device 0 &

# python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf  --input_file ./cache/Meta-Llama-3-8B-Instruct/multihop_ent10_pruning30_gpt.json_0-200 --device 2 &


# rgb llama3.1 0
# python dep_generate.py --model_name ./model/Llama3.1-8B-Instruct-hf-2024-12-14_18-36-52/checkpoint-187 --input_file ./cache/Meta-Llama-3-8B-Instruct/rgb_ent10_pruning30_gpt.json_0-300 --device 0 &

# python dep_generate.py --model_name /home/hdd/model/Llama3.1-8B-Instruct-hf  --input_file ./cache/Meta-Llama-3-8B-Instruct/rgb_ent10_pruning30_gpt.json_0-300 --device 2 &



# python dep_generate.py --model_name ./model/Llama3.1-8B-Instruct-hf-2024-12-15_22-54-06/checkpoint-95 --input_file ./cache/Meta-Llama-3-8B-Instruct/rgb_ent10_pruning30_gpt.json_0-300 --device 0 &
# python dep_generate.py --model_name ./model/Llama3.1-8B-Instruct-hf-2024-12-15_22-54-06/checkpoint-95 --input_file ./cache/Meta-Llama-3-8B-Instruct/multihop_ent10_pruning30_gpt.json_0-200 --device 1 &



python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct  --input_file ./cache/Meta-Llama-3-8B-Instruct/rgb_ent10_pruning30_gpt.json_0-300 --device 0 &

python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct  --input_file ./cache/Meta-Llama-3-8B-Instruct/multihop_ent10_pruning30_gpt.json_0-200 --device 1 &


