import argparse
import logging
# import sys
# import json
import torch
import numpy as np
import matplotlib.pyplot as plt
# from matplotlib.patches import Polygon
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from rag import graphrag

model_id = "/home/hdd/model/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id,
                                             torch_dtype=torch.float16,
                                             device_map="auto",
                                             attn_implementation="eager",
                                             max_memory={
                                                 0: "10GB",
                                                 1: "10GB",
                                                 2: "10GB",
                                                 3: "10GB"
                                             })


def checkanswer(prediction, ground_truth, verbose=False):

    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if isinstance(instance, list):
            flag = False
            instance = [i.lower() for i in instance]
            for i in instance:
                if i in prediction:
                    flag = True
                    break
        else:
            instance = instance.lower()
            if instance not in prediction:
                flag = False
        labels.append(int(flag))

    if verbose:
        print(
            f'\nprediction: {prediction}, \nground_truth: {ground_truth}, \nlabels: {labels}\n'
        )

    return labels


def get_accuracy(labels, info=None):
    tt = 0
    for label in labels:
        if 0 not in label and 1 in label:
            tt += 1
    acc = tt / len(labels)

    if info:
        print(f"{info} accuracy {acc}\n")

    return acc


def get_token_ranges(prompt, documents, question):
    preamble = "[INST] <<SYS>>\nWrite a high-quality answer for the given question using only the following relevant search results.\n<</SYS>>\n\n"

    ranges = []
    current_pos = len(tokenizer(preamble)['input_ids'])

    for i, doc in enumerate(documents):
        doc_tokens = len(tokenizer(doc + "\n\n")['input_ids'])
        ranges.append({
            'name': f'Document {i+1}',
            'start': current_pos,
            'end': current_pos + doc_tokens
        })
        current_pos += doc_tokens

    task = f"Please answer the question based on the context. The answer to the question is a word or entity. Answer directly without explanation.\nQuestion: {question}\nAnswer: "
    separator_tokens = len(tokenizer(task)['input_ids'])
    ranges.append({
        'name': 'Question',
        'start': current_pos,
        'end': current_pos + separator_tokens
    })

    return ranges


def process_attention_matrices(attentions, tokenizer, decoded_text):
    processed_matrices = []
    sequence_lengths = []
    for layer_idx in range(len(attentions)):
        attn_matrix = attentions[layer_idx][31]
        attn_matrix = attn_matrix.squeeze(0).sum(dim=0)
        attn_matrix = attn_matrix.detach().cpu().numpy()
        if layer_idx > 0:
            attn_matrix = attn_matrix[-1:]

        processed_matrices.append(attn_matrix)
        sequence_lengths.append(attn_matrix.shape[1])

    return processed_matrices, sequence_lengths


def create_attention_visualization(processed_matrices, sequence_lengths,
                                   tokenizer, context, decoded_text,
                                   token_ranges, output_path):
    total_height = processed_matrices[0].shape[0] + len(processed_matrices) - 1
    total_width = sequence_lengths[-1]

    combined_attention = np.zeros((total_height, total_width))

    current_row = 0
    for idx, matrix in enumerate(processed_matrices):
        rows, cols = matrix.shape
        combined_attention[current_row:current_row + rows, :cols] = matrix
        current_row += rows if idx == 0 else 1

    plt.figure(figsize=(20, 20))
    plt.imshow(combined_attention,
               cmap='Blues',
               aspect='auto',
               vmin=0,
               vmax=0.5)

    # for token_range in token_ranges:
    #     start, end = token_range['start'], token_range['end']
    #     triangle = np.array([[start, start], [start, end], [end, end]])
    #     polygon = Polygon(triangle, closed=True, fill=False, edgecolor='red', linewidth=2, label=token_range['name'])
    #     plt.gca().add_patch(polygon)

    plt.colorbar()
    plt.title("Attention Pattern Visualization")
    plt.xlabel("Key Tokens")
    plt.ylabel("Query Tokens")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_and_visualize(prompt,
                           model,
                           tokenizer,
                           token_ranges,
                           output_path,
                           max_length=2600):
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    output = model.generate(inputs.input_ids,
                            max_length=max_length,
                            output_attentions=True,
                            do_sample=False,
                            output_hidden_states=True,
                            return_dict_in_generate=True)

    sequences = output.sequences
    attentions = output.attentions
    decoded_text = tokenizer.batch_decode(
        sequences,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False)[0]

    processed_matrices, sequence_lengths = process_attention_matrices(
        attentions, tokenizer, decoded_text)

    create_attention_visualization(processed_matrices, sequence_lengths,
                                   tokenizer, prompt, decoded_text,
                                   token_ranges, output_path)

    return attentions, decoded_text


def main():
    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model", type=str, default="llama2:13b")
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=10,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    data = graphrag(args)

    preamble = "[INST] <<SYS>>\nWrite a high-quality answer for the given question using only the following relevant search results.\n<</SYS>>\n\n"

    labels = []
    i = 0
    for item in tqdm(data, desc="Processing questions"):
        question_id = item['id']
        question = item['question']
        documents = item['context']
        answer = item['answer']

        task = f"Please answer the question based on the context. The answer to the question is a word or entity. Answer directly without explanation.\nQuestion: {question}\nAnswer: "

        prompt = preamble
        for doc in documents:
            prompt += doc + "\n\n"

        eval_prompt = prompt + task

        token_ranges = get_token_ranges(eval_prompt, documents, question)
        i += 1
        output_path = f'attention/{i}.png'

        print(f"Processing question ID {question_id}")

        attentions, decoded_text = generate_and_visualize(
            eval_prompt, model, tokenizer, token_ranges, output_path)

        print(f"Question: {question}")
        print(f"Generated Answer: {decoded_text}")
        print(f"Visualization saved to: {output_path}\n")

        label = checkanswer(decoded_text, answer)
        labels.append(label)
    print(get_accuracy(labels))


if __name__ == "__main__":
    main()
