import json
import random

from utils import checkanswer, get_accuracy, read_json, save_to_json


def get_length(context_list: list[str]):
    total_length = sum(len(s) for s in context_list)
    return total_length


def process_topk(k=4, file_path="rgb_ent10_pruning10.json0-300"):
    data = read_json(file_path)
    for item in data:
        search_context = item.get("context", [])
        sorted_context = sorted(search_context, key=get_length, reverse=True)
        topk_context = sorted_context[:k]
        item["context"] = topk_context

    save_to_json("rgb_ent10_top4_pruning10.json", data)


def change_context_str(file_path="rgb_ent10_top4_pruning10_test.json", delimiter=" "):
    data = read_json(file_path)
    for idx, item in enumerate(data):
        # 获取 'context' 数据，假设是二维列表
        context = item.get("context", [])

        # 检查 'context' 是否为列表的列表
        if isinstance(context, list) and all(
            isinstance(sublist, list) for sublist in context
        ):
            # 对每个子列表进行字符串拼接
            concatenated_sublists = [delimiter.join(sublist) for sublist in context]
            # 将所有子列表的拼接结果再拼接成一个单一字符串
            full_context_str = delimiter.join(concatenated_sublists)
            # 更新 'context_str' 属性
            item["context_str"] = full_context_str
        else:
            # 如果 'context' 不是二维列表，输出警告并跳过
            print(f"警告: 项目索引 {idx} 的 'context' 字段不是列表的列表，无法处理。")

    # 将修改后的数据写回文件
    save_to_json(file_path, data)


def fliter_unenough(file_path, threshold):
    data = read_json(file_path)
    for item in data:
        search_context = item.get("context", [])
        sorted_context = sorted(search_context, key=get_length, reverse=True)
        filtered_context = [
            sublist for sublist in sorted_context if get_length(sublist) >= threshold
        ]
        item["context"] = filtered_context

    save_to_json(file_path, data)


def random_select_ent(file_path, k):
    data = read_json(file_path)
    for idx, item in enumerate(data):
        search_context = item.get("context", [])
        if isinstance(search_context, list):
            num_sublists = len(search_context)
            if num_sublists == 0:
                print(f"信息: 项目索引 {idx} 的 'context' 为空列表，跳过。")
                continue
            elif num_sublists < k:
                print(
                    f"信息: 项目索引 {idx} 的 'context' 只有 {num_sublists} 个子列表，无法选择 {k} 个，保留所有子列表。"
                )
                selected_context = search_context
            else:
                selected_context = random.sample(search_context, k)
                print(f"项目索引 {idx} 的 'context' 随机选择了 {k} 个子列表。")
            # 更新 'context' 字段
            item["context"] = selected_context
        else:
            print(f"警告: 项目索引 {idx} 的 'context' 不是列表类型，无法处理。")

    save_to_json(file_path, data)


# 一般需要先调用 process_topk 获取前topk个context然后再change_context_str


# 一般需要先调用 fliter_unenough过滤掉不足的ent 再调用random_select_ent随机选k个


def remain_k(
    file_path="rgb_ent4_pruning3.json", k=3, output_file="rgb_ent4_pruning3.json"
):
    """
    对 JSON 文件中的每个元素的 'context' 字段中的每个子列表只保留前 k 个元素。

    参数：
    - file_path (str): 输入的 JSON 文件路径，默认为 "rgb_ent4_pruning3.json"。
    - k (int): 要保留的前 k 个元素，默认为 3。
    - output_file (str, optional): 输出的 JSON 文件路径。如果未指定，则覆盖原文件。
    """
    # 读取数据
    data = read_json(file_path)

    if not isinstance(data, list):
        print(f"错误: JSON 文件中的数据不是列表类型。")
        return

    # 遍历每个元素
    for idx, item in enumerate(data):
        search_context = item.get("context", [])

        if not isinstance(search_context, list):
            print(f"警告: 项目索引 {idx} 的 'context' 字段不是列表类型，无法处理。")
            continue

        # 遍历每个子列表
        for sub_idx, sub_list in enumerate(search_context):
            if isinstance(sub_list, list):
                original_length = len(sub_list)
                # 仅保留前 k 个元素
                if original_length > k:
                    data[idx]["context"][sub_idx] = sub_list[:k]
                    print(
                        f"信息: 项目索引 {idx} 的子列表 {sub_idx} 长度从 {original_length} 缩减到 {k}。"
                    )
                else:
                    print(
                        f"信息: 项目索引 {idx} 的子列表 {sub_idx} 长度为 {original_length}，无需缩减。"
                    )
            else:
                print(
                    f"警告: 项目索引 {idx} 的 'context' 字段中的子列表 {sub_idx} 不是列表类型，无法处理。"
                )

    save_to_json(output_file, data)
    print(f"处理完成，已保存到 '{output_file}'。")


if __name__ == "__main__":

    # file_path = "rgb_ent80_pruning30.json"

    # fliter_unenough(file_path=file_path,threshold = 300)
    # random_select_ent(file_path = file_path,k=4)
    # change_context_str(file_path=file_path)
    remain_k()
