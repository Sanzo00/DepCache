import json
import os


def process_log_file(filepath, baselne_line=0, cpu_line=1):
    all_cache_hit_rate = []
    all_ttft = []
    all_cache_hit_rate_cpu = []
    all_ttft_cpu = []

    with open(filepath, "r") as f:
        lines = f.readlines()

    if len(lines) < baselne_line or len(lines) < cpu_line:
        raise ValueError("文件行数与输入不匹配!")

    dataset_name = os.path.splitext(os.path.basename(filepath))[0]

    data1 = json.loads(lines[baselne_line])
    metrics1 = data1.get("metrics", {})
    all_cache_hit_rate = metrics1.get("all_cache_hit_rate", [])
    all_ttft = metrics1.get("all_ttft", [])
    avg_ttft = metrics1.get("ttft_mean", None)
    avg_cache_hit_rate = metrics1.get("cache_hit_rate_mean", None)

    data2 = json.loads(lines[cpu_line])
    metrics2 = data2.get("metrics", {})
    all_cache_hit_rate_cpu = metrics2.get("all_cache_hit_rate", [])
    avg_cache_hit_rate_cpu = metrics2.get("cache_hit_rate_mean", None)

    print("len(all_cache_hit_rate):", len(all_cache_hit_rate))
    print("len(all_ttft):", len(all_ttft))
    print("len(all_cache_hit_rate_cpu):", len(all_cache_hit_rate_cpu))
    if not (len(all_cache_hit_rate) == len(all_ttft) == len(all_cache_hit_rate_cpu)):
        raise ValueError("三个列表长度不一致")

    for ttft, cache_cpu, cache in zip(
        all_ttft, all_cache_hit_rate_cpu, all_cache_hit_rate
    ):
        if cache == 0 or cache_cpu == 0:
            ttft_cpu = 0
        else:
            ttft_cpu = ttft / (cache_cpu / cache)
        all_ttft_cpu.append(ttft_cpu)

    avg_ttft_cpu = sum(all_ttft_cpu) / len(all_ttft_cpu)
    print(f"ttft_cpu 平均值: {avg_ttft_cpu:.6f}")

    metrics_data = {
        "dataset": dataset_name,
        "avg_ttft": round(avg_ttft, 6),
        "avg_cache_hit_rate": round(avg_cache_hit_rate, 6),
        "avg_ttft_cpu": round(avg_ttft_cpu, 6),
        "avg_cache_hit_rate_cpu": round(avg_cache_hit_rate_cpu, 6),
    }

    with open("./data.log", "a") as f:
        f.write(json.dumps(metrics_data) + "\n")


if __name__ == "__main__":
    # 要处理数据的所在行
    baselne_line = 6
    cpu_line = 7
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/multihop_llama3_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/rgb_llama3_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/dragonball_llama3_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/rgb_qwen_14b_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/dragonball_qwen_14b_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/multihop_qwen_14b_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/rgb_qwen_32b_mem4.log", baselne_line, cpu_line)
    # process_log_file("/home/yangxb/rag-cache/experiment/cpu_offload/result/dragonball_qwen_32b_mem4.log", baselne_line, cpu_line)
    process_log_file(
        "/home/yangxb/rag-cache/experiment/cpu_offload/result/multihop_qwen_32b_mem4.log",
        baselne_line,
        cpu_line,
    )
