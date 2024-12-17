# ### train 
# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file cache/rgb/train.json --device 0 > ./log/train-llama-3-8b-instruct.log &

# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B --input_file cache/rgb/train.json --device 1 > ./log/train-llama-3-8b.log &

# python dep_generate.py --model_name ./model/2024-11-16_20-22-49-dep-llma3-8b/checkpoint-40 --input_file cache/rgb/train.json --device 2 > ./log/train-llama-3-8b-fintuning.log &

# python dep_generate.py --model_name ./model/2024-11-16_19-09-41-dep-llma3-8b-instruct/checkpoint-40 --input_file cache/rgb/train.json --device 3 > ./log/train-llama-3-8b-instruct-fintuning.log &



# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-5  --input_file cache/rgb/test.json --device 0 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-10  --input_file cache/rgb/test.json --device 1 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-15  --input_file cache/rgb/test.json --device 2 &

# wait

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-5  --input_file cache/rgb/train.json --device 0 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-10  --input_file cache/rgb/train.json --device 1 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-17_21-12-22/checkpoint-15  --input_file cache/rgb/train.json --device 2 &



# wait


#### Meta-Llama-3-8B-Instruct
# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file cache/rgb/test.json --device 0 &
# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file cache/rgb/train.json --device 0 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-18_15-56-30/checkpoint-15 --input_file cache/rgb/test.json --device 0 &
# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-18_15-56-30/checkpoint-15 --input_file cache/rgb/train.json --device 1 &



#### Meta-Llama-3-8B
# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-2024-11-18_14-58-55/checkpoint-15  --input_file cache/rgb/train.json --device 0 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-2024-11-18_14-58-55/checkpoint-15  --input_file cache/rgb/test.json --device 1 &


# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-2024-11-18_16-34-47/checkpoint-15 --input_file cache/rgb/test.json --device 0 &
# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-2024-11-18_16-34-47/checkpoint-15 --input_file cache/rgb/train.json --device 1 &


# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31 --input_file cache/rgb/all.json --device 0 &
# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31 --input_file cache/rgb/train.json --device 1 &


# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_18-25-09/checkpoint-44 --input_file cache/rgb/all.json --device 3 &





# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31/ --input_file cache/rgb/all.json --device 0 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31/ --input_file cache/rgb/train.json --device 1 &

# python dep_generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2024-11-19_07-49-44/checkpoint-31/ --input_file cache/rgb/test.json --device 2 &





# ### test 
# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file cache/rgb/test.json --device 0 > ./log/test-llama-3-8b-instruct.log &

# python dep_generate.py --model_name /home/hdd/model/Meta-Llama-3-8B --input_file cache/rgb/test.json --device 1 > ./log/test-llama-3-8b.log &

# python dep_generate.py --model_name ./model/2024-11-16_20-22-49-dep-llma3-8b/checkpoint-40 --input_file cache/rgb/test.json --device 2 > ./log/test-llama-3-8b-fintuning.log &

# python dep_generate.py --model_name ./model/2024-11-16_19-09-41-dep-llma3-8b-instruct/checkpoint-40 --input_file cache/rgb/test.json --device 3 > ./log/test-llama-3-8b-instruct-fintuning.log &


# #!/bin/bash

# model_names=(
#     "/home/hdd/model/Meta-Llama-3-8B-Instruct"
#     "/home/hdd/model/Meta-Llama-3-8B"
#     "./model/2024-11-16_20-22-49-dep-llma3-8b/checkpoint-40"
#     "./model/2024-11-16_19-09-41-dep-llma3-8b-instruct/checkpoint-40"
# )

# log_files=(
#     "./log/test-llama-3-8b-instruct-wo-fintuning.log"
#     "./log/test-llama-3-8b-wo-fintuning.log"
#     "./log/test-llama-3-8b-fintuning.log"
#     "./log/test-llama-3-8b-instruct-fintuning.log"
# )

# input_file="cache/rgb/test.json"

# for i in "${!model_names[@]}"; do
#     model_name="${model_names[$i]}"
#     log_file="${log_files[$i]}"
#     device=$i
#     # python dep_generate.py --model_name "$model_name" --input_file "$input_file" --device "$device" > "$log_file" &
#     echo "python dep_generate.py --model_name "$model_name" --input_file "$input_file" --device "$device" > "$log_file" &"
# done

# wait  # 等待所有后台任务完成
