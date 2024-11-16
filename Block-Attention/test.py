import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from utils import get_accuracy, checkanswer
from llama_index.core.utils import print_text
import argparse
from src.data.dep import get_dataset as get_dataset_dep

MODEL_DIRS = [
    "/home/hdd/model/Meta-Llama-3-8B-Instruct",
    "/home/yujy/rag-cache/Block-Attention/model/2024-11-15_18-46-09/checkpoint-40",
    "/home/yujy/rag-cache/Block-Attention/model/2024-11-15_22-03-48/checkpoint-40",
    "/home/hdd/model/Meta-Llama-3-8B",
]

def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate the trained model on a test dataset.")
    parser.add_argument('--test_fp', type=str, default='./cache/rgb/train.json', help='Path to the test dataset file.')
    parser.add_argument('--max_new_tokens', type=int, default=50, help='Maximum number of new tokens to generate.')
    args = parser.parse_args()
    return args

def load_tokenizer(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print_text("Tokenizer loaded successfully!\n", color='green')
    return tokenizer

def load_model(model_dir, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        use_cache=False,
    )
    model.to(device)
    model.eval()
    print_text("Model loaded successfully!\n", color='green')
    return model

def load_test_data(test_fp, tokenizer, max_length=2000):
    dataset = get_dataset_dep(fp=test_fp, tokenizer=tokenizer, max_length=max_length, train_prompt=False)
    print_text("Test data loaded successfully!\n", color='green')
    return dataset.dataset.raw_dataset

def evaluate_model(model, tokenizer, test_data, device, max_new_tokens):
    all_labels = []
    correct_ids = []
    for i, item in enumerate(test_data):
        prompt = item['prompt']
        answer = item['answers'][0]
        inputs = tokenizer(prompt, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=True,
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if generated_text.startswith(prompt):
            generated_answer = generated_text[len(prompt):].strip()
        else:
            generated_answer = generated_text.strip()

        label = checkanswer(generated_answer, answer)
        all_labels.append(label)

        item['generated'] = generated_answer
        item['label'] = label

    accuracy = get_accuracy(all_labels)
    print_text(f"Overall Accuracy: {accuracy}\n", color='green')
    print_text(f"Correct Question IDs: {correct_ids}\n", color='cyan')
    return accuracy

def main():
    args = parse_arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for model_idx, model_dir in enumerate(MODEL_DIRS):
        print_text(f"Testing model: {model_dir}\n", color='yellow')

        tokenizer = load_tokenizer(model_dir)
        model = load_model(model_dir, device)
        test_data = load_test_data(args.test_fp, tokenizer)
        accuracy = evaluate_model(model, tokenizer, test_data, device, args.max_new_tokens)

        print_text(f"Model {model_dir} testing completed. Accuracy: {accuracy}\n", color='green')

        del model
        del tokenizer
        del test_data
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
