import argparse
import os

import torch
from llama_index.core.utils import print_text
from rag import llm_generate, load_llm
from src.data.dep import get_dataset as get_dataset_dep
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import checkanswer, get_accuracy

MODEL_DIRS = [
    "/home/hdd/model/Meta-Llama-3-8B-Instruct",
    "/home/yujy/rag-cache/depattn/model/2024-11-15_18-46-09/checkpoint-40",
    "/home/yujy/rag-cache/depattn/model/2024-11-15_22-03-48/checkpoint-40",
    "/home/hdd/model/Meta-Llama-3-8B",
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate the trained model on a test dataset."
    )
    parser.add_argument(
        "--test_fp",
        type=str,
        default="./cache/rgb/test.json",
        help="Path to the test dataset file.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=50,
        help="Maximum number of new tokens to generate.",
    )
    args = parser.parse_args()
    return args


def load_test_data(test_fp, tokenizer, max_length=2000):
    dataset = get_dataset_dep(
        fp=test_fp, tokenizer=tokenizer, max_length=max_length, train_prompt=False
    )
    print_text("Test data loaded successfully!\n", color="green")
    return dataset.dataset.raw_dataset


def evaluate_model_with_rag(model, tokenizer, test_data):
    all_labels = []

    for item in test_data:
        prompt = item["prompt"]
        answer = item["answers"][0]

        generated_answer = llm_generate(prompt, model, tokenizer)

        label = checkanswer(generated_answer, answer)
        all_labels.append(label)

        item["generated"] = generated_answer
        item["label"] = label

    accuracy = get_accuracy(all_labels)
    print_text(f"Overall Accuracy: {accuracy}\n", color="green")
    return accuracy


def main():
    args = parse_arguments()

    for model_idx, model_dir in tqdm(enumerate(MODEL_DIRS)):
        print_text(f"Testing model: {model_dir}\n", color="yellow")

        model, tokenizer = load_llm(model_dir)

        test_data = load_test_data(args.test_fp, tokenizer)

        accuracy = evaluate_model_with_rag(model, tokenizer, test_data)

        print_text(
            f"Model {model_dir} testing completed. Accuracy: {accuracy}\n",
            color="green",
        )

        del model
        del tokenizer
        del test_data
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
