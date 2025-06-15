import argparse
import random
import sys

from tqdm import tqdm

from utils import (
    checkanswer,
    checkanswer_rougel,
    create_dir,
    file_exist,
    get_accuracy,
    get_accuracy_rougel,
    get_date_now,
    read_json,
    save_to_json,
)
from utils.base import print_text

sys.path.append(".")


def sample_question(
    data,
    num,
    log_file,
):

    if num > len(data):
        raise ValueError("num should be less than or equal to the length of data.")

    random.seed(42)
    # random.seed(400)
    sample_data = random.sample(data, num)

    all_labels = []
    data = []

    for i, item in enumerate(tqdm(sample_data, total=len(sample_data))):
        id = item.get("id")
        answer = item.get("answer")
        generated = item.get("generated", item.get("generate", None))

        if id is None or answer is None or generated is None:
            print_text(f"第 {i} 条数据存在字段缺失：", color="red")
            print_text(
                f"id: {id}\nanswer: {answer}\ngenerated: {generated}", color="red"
            )
            print_text(f"完整内容如下：\n{item}\n", color="red")
            choice = input("是否继续运行？(y/n): ").strip().lower()
            if choice != "y":
                print("程序中止。")
                sys.exit(1)
            else:
                continue  # 跳过本条数据

        label = checkanswer(generated, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        print_text(f"id_{i}: {id}\n", color="blue")
        print_text(f"response_{i}: {generated}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")

        item["label"] = label
        item["accuracy"] = accuracy

        data.append(item)
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "accuracy": get_accuracy(all_labels),
            "sample_num": len(sample_data),
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=str,
        nargs="+",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=-1,
    )
    args = parser.parse_args()
    print(args)

    file_parts = args.input_file[0].split("/")
    model = file_parts[-2] if len(file_parts) >= 2 else file_parts[-1]
    create_dir(f"./log_sample_question/{model}")

    all_data = []
    for file_path in args.input_file:
        assert file_exist(file_path), f"文件不存在: {file_path}"
        part_data = read_json(file_path=file_path)[:-1]
        # part_data = read_json(file_path=file_path)
        all_data.extend(part_data)

    print(f"共载入 {len(all_data)} 条数据，来自文件：{args.input_file}")

    file_name = args.input_file[0].split("/")[-1]
    dataset = file_name.split("_")[0]
    log_file = (
        f"./log_sample_question/{model}/{dataset}_num{args.num}_{get_date_now()}.json"
    )
    if "dragonball" in dataset:
        checkanswer = checkanswer_rougel
        get_accuracy = get_accuracy_rougel
    sample_question(
        all_data,
        args.num,
        log_file,
    )
