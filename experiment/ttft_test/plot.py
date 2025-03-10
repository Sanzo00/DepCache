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


# List of log files
log_files = ["wo_radix_cache.log", "fcfs.log", "lpm.log", "hicache.log"]

# Prepare a DataFrame to store the parsed data
all_data = pd.DataFrame()

# Parse each log file
for log_file in log_files:
    df = parse_log_file(log_file)
    # print(df)
    df["File"] = log_file  # Add the file name for identification
    all_data = pd.concat([all_data, df])

# Plotting
plt.figure(figsize=(10, 6))

for log_file in log_files:
    subset = all_data[all_data["File"] == log_file]
    plt.plot(subset["Throughput"], subset["Median TTFT"], label=log_file)

plt.xlabel("Achieved Throughput (req/s)")
plt.ylabel("Median TTFT (s)")
plt.title("Throughput vs Median TTFT for Multi-turn Conversation")
plt.legend(title="Settings")
plt.grid(True)

# Save the plot to a file
plt.savefig("throughput_vs_median_ttft.png")

# Close the plot to free memory
plt.close()
