import re

import matplotlib.pyplot as plt
import pandas as pd


# Function to parse log file and extract data
def parse_log_file(file_path):
    with open(file_path, "r") as file:
        log_content = file.read()

    # Regular expression to extract Median TTFT and Throughput values
    # pattern = re.compile(r"Median TTFT: ([\d\.]+)\s+.*?Throughput:\s+([\d\.]+)")
    # pattern = re.compile(r"Median TTFT:\s*([\d\.]+)\s*.*?Throughput:\s*([\d\.]+)")
    ttft_pattern = re.compile(r"Median TTFT:\s*([\d\.]+)")
    throughput_pattern = re.compile(r"Throughput:\s*([\d\.]+)")

    # Find all matches
    ttft_matche = ttft_pattern.findall(log_content)
    throughput_matche = throughput_pattern.findall(log_content)

    # Prepare data for DataFrame
    data = {
        "Median TTFT": [float(m) for m in ttft_matche],
        "Throughput": [float(m) for m in throughput_matche],
    }

    return pd.DataFrame(data)


DATASETS = ["rgb_llama3"]
# DATASETS = ['multihop_llama3', 'rgb_llama3']
DISTRIBUTIONS = ["poisson", "uniform"]

import json

from utils import file_exist


def parse_result(path):

    assert file_exist(path), path

    result_data = []

    with open(path, "r") as f:
        for line in f:
            result_data.append(json.loads(line.strip()))

    # assert result_data[0]['attention_type'] == attn_type

    # plt.legend()
    throughput = [item["metrics"]["throughput"] for item in result_data]
    avg_ttft = [item["metrics"]["ttft_mean"] for item in result_data]
    mid_ttft = [item["metrics"]["ttft_median"] for item in result_data]
    cache_hit_rate = [item["metrics"]["cache_hit_rate"] for item in result_data]

    return throughput, avg_ttft, mid_ttft, cache_hit_rate


def plot_one(X, Y, save_path, labels):

    plt.figure(figsize=(10, 6))
    plt.xlabel("Achieved Throughput (req/s)")
    plt.ylabel("Median TTFT (s)")
    plt.title("Throughput vs Median TTFT for Multi-turn Conversation")
    # plt.legend(title="Settings")
    plt.grid(True)

    for x, y, label in zip(X, Y, labels):
        plt.plot(x, y, label=label)
    plt.legend()

    plt.savefig(save_path)

    print(f"save to {save_path}")


from utils import create_dir

create_dir("./pdf")

for dataset in ["rgb_llama3"]:
    for dist in ["poisson", "uniform"]:

        X_throuthput = []
        Y_ttft = []
        for attn in ["depattn", "selfattn"]:
            result_file = f"./result/{dataset}_{dist}_{attn}.log"
            throughput, avg_ttft, mid_ttft, cache_hit_rate = parse_result(result_file)

            sorted_data = sorted(zip(throughput, avg_ttft))
            sorted_throughput, sorted_avg_ttft = zip(*sorted_data)

            X_throuthput.append(sorted_throughput)
            Y_ttft.append(sorted_avg_ttft)

            # print(throughput)
            # print(avg_ttft)

        plot_one(
            X_throuthput, Y_ttft, f"./pdf/{dataset}_{dist}.png", ["depattn", "selfattn"]
        )


# # List of log files
# log_files = ["wo_radix_cache.log"]

# # Prepare a DataFrame to store the parsed data
# all_data = pd.DataFrame()

# # Parse each log file
# for log_file in log_files:
#     df = parse_log_file(log_file)
#     # print(df)
#     df["File"] = log_file  # Add the file name for identification
#     all_data = pd.concat([all_data, df])

# # Plotting
# plt.figure(figsize=(10, 6))

# for log_file in log_files:
#     subset = all_data[all_data["File"] == log_file]
#     plt.plot(subset["Throughput"], subset["Median TTFT"], label=log_file)

# plt.xlabel("Achieved Throughput (req/s)")
# plt.ylabel("Median TTFT (s)")
# plt.title("Throughput vs Median TTFT for Multi-turn Conversation")
# plt.legend(title="Settings")
# plt.grid(True)

# # Save the plot to a file
# plt.savefig("throughput_vs_median_ttft.png")

# # Close the plot to free memory
# plt.close()
