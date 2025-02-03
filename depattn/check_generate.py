from llama_index.core.utils import print_text

from utils import read_json

# without </s>
file_b = "./cache/baseline_4omini/multihop_ent10_pruning30_gpt_Mistral-7B-Instruct-v0.3.json_0-200"

# with </s>
file_a = "./cache/baseline_4omini/multihop_ent10_pruning30_gpt_Mistral-7B-Instruct-v0.3.json_0-200_2"


data_a = read_json(file_a)
data_b = read_json(file_b)

filea_right_fileb_wrong = 0
for item_a, item_b in zip(data_a, data_b):
    id_a, prompt_a, generate_a, label_a, answer_a = (
        item_a["id"],
        item_a["prompt"],
        item_a["generated"],
        item_a["label"],
        item_a["answer"],
    )

    id_b, prompt_b, generate_b, label_b, answer_b = (
        item_b["id"],
        item_b["prompt"],
        item_b["generated"],
        item_b["label"],
        item_b["answer"],
    )

    # assert prompt_a == prompt_b
    assert id_a == id_b
    assert answer_a == answer_b

    if 0 not in label_a and label_a != label_b:
        filea_right_fileb_wrong += 1
        print(f"####### id: {id_a}")
        print_text(f"answer: {answer_a}\n", color="yellow")
        print_text(f"generate_a: {generate_a!r}\n", color="green")
        print_text(f"label_a: {label_a!r}\n", color="green")
        print_text(f"generate_b: {generate_b!r}\n", color="red")
        print_text(f"label_b: {label_b!r}\n", color="red")
        print()

print("file a is right, file b is whrong", filea_right_fileb_wrong)
