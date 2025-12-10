## DataProcess

1. First, create a symbolic link from the data directory to the depattn directory.


```bash
cd DepCache/depattn

ln -s /home/hdd2/dataset/depattn/cache cache
ln -s /home/hdd2/dataset/depattn/model model
```

2. prepare training data

    We use the [TQA dataset](https://github.com/Sanzo00/DepCache/blob/main/data/tqa.py) as the training data for fine-tuning.

- extract the triplets follw the instruction in [`triplet/README.md`](https://github.com/Sanzo00/DepCache/blob/main/triplet/README.md)

- insert the triplet into the database follow the instruction in the [`database/README.md`](https://github.com/Sanzo00/DepCache/blob/main/database/README.md)



- Generate the retrieval dataset for GraphRAG
    ```bash
    python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 0 --end 5000 --device 0 &
    python graphrag.py --dataset tqa --ent 10 --pruning 30 --num 10000 --start 5000 --end 10000 --device 1 &

    # merge retrieval results
    python merge_data.py
    ```

- generate the ground-truth

    ```bash
    python gen_train_data.py --model gpt --pruning 30 --dataset dep --start 0 --end 100 &
    python gen_train_data.py --model gpt --pruning 30 --dataset dep --start 100 --end 200 &

    # Merge generated data files
    python merge_data.py

    # Split the data into 'known' and 'unknown' subsets
    python unknown_data.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000

    # Convert GPT-generated responses into instruction templates for other models
    python convert_prompt.py --input ./cache/gpt/dep_ent10_pruning30_gpt.json0-10000_known
    ```


## Training

```bash
bash train_scripts/dep_llama3.sh >> llama3.log
bash train_scripts/dep_mistral.sh >> mistral.log
```

Config Descriptions:

- `PROJECT_DIR`: Absolute path of the `depattn` directory
- `DS_CONFIG`: Path to the DeepSpeed config file, specifying training strategy and resource management.
- `MODEL_NAME`: Path to the pretrained model to be fine-tuned.
- `MODEL_LOG_NAME`: Identifier for logging and checkpoint naming.
- `TRAIN_FP`: Path to the training data file containing input samples.
- `EVAL_FP`: Path to the evaluation data file for validation during training.
- `SAVE_DIR`: Directory to save trained model checkpoints.


## Inference

1. use `baseline.py`

    ```bash
    python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --input_file ./cache/rgb_ent10_pruning30_llama3_0-300.json --device 0

    python baseline.py --model /home/hdd/model/Mistral-7B-Instruct-v0.3 --input_file ./cache/rgb_ent10_pruning30_llama3_0-300.json --device 1
    ```

2. Use `generate.py` to obtain the generated results according to the `Dependency Attention` method.

```bash
python generate.py --model_name ./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67 --input_file ./cache/rgb_ent10_pruning30_llama3_0-300.json --device 0

--model_name: Path to the fine-tuned model
--input_file: Test dataset
--device: Specify the GPU for inference.
```
