# 统计实验结果
import json
import os


def extract_log_info(directory):
    result = []

    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        if filename.endswith(".json"):
            file_path = os.path.join(directory, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)
                    if isinstance(data, list):
                        for entry in data:
                            avg_generate_time = entry.get("avg_generate_time")
                            avg_input_length = entry.get("avg_input_length")
                            # 只有两个字段都存在才记录
                            if (
                                avg_generate_time is not None
                                and avg_input_length is not None
                            ):
                                result.append(
                                    {
                                        "file": filename,
                                        "avg_generate_time": avg_generate_time,
                                        "avg_input_length": avg_input_length,
                                    }
                                )
            except (json.JSONDecodeError, FileNotFoundError) as e:
                print(f"Error reading {filename}: {e}")

    return result


if __name__ == "__main__":
    log_directory = "./log/ent10_limit30"
    extracted_info = extract_log_info(log_directory)

    for item in extracted_info:
        print(item)

    # 你也可以选择将结果保存到一个新的 JSON 文件
    with open("extracted_log_info.json", "w", encoding="utf-8") as output_file:
        json.dump(extracted_info, output_file, ensure_ascii=False, indent=4)
    print(len(extracted_info))
    print("Data extraction complete!")
