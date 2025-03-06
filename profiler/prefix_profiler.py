import argparse
import json
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import requests
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Profiler ")
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="host",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=30000,
        help="port",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="/home/hdd/model/Meta-Llama-3-8B-Instruct",
        help="model path",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=4000,
        help="longest length",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=200,
        help="test steps",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="sglang_cache_metrics.jsonl",
        help="result, will be used by PGDSFRadixCache",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed (default 42)",
    )
    return parser.parse_args()


def log_results(data, file_path):
    data["timestamp"] = datetime.now().isoformat()
    with open(file_path, "a") as f:
        f.write(json.dumps(data) + "\n")


class SGLangCacheProfiler:
    def __init__(self, args):
        self.args = args
        self.generate_url = f"http://{args.host}:{args.port}/generate"
        self.flush_url = f"http://{args.host}:{args.port}/flush_cache"

        np.random.seed(args.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
        print(f"Have load tokenizer: {args.tokenizer_path}")
        print(f"size of vocab: {len(self.tokenizer.get_vocab())}")

        self.total_tokens = args.total_tokens
        self.step_size = args.step_size

        self.test_points = list(
            range(0, self.total_tokens + self.step_size, self.step_size)
        )
        if self.test_points[-1] > self.total_tokens:
            self.test_points[-1] = self.total_tokens

    def generate_random_tokens(self, count):
        vocab_size = len(self.tokenizer.get_vocab())
        token_ids = np.random.randint(1000, min(30000, vocab_size), count).tolist()
        return token_ids

    def token_ids_to_text(self, token_ids):
        return self.tokenizer.decode(token_ids)

    def request_sglang_process(self, prompt):
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 1,
            },
            "stream": False,
        }

        headers = {}
        st = time.perf_counter()

        try:
            response = requests.post(
                url=self.generate_url, json=payload, headers=headers
            )
            processing_time = time.perf_counter() - st

            if response.status_code == 200:
                response_data = response.json()
                meta_info = response_data.get("meta_info", {})
                cached_tokens = meta_info.get("cached_tokens", 0)
                prompt_tokens = meta_info.get("prompt_tokens", 0)

                result = {
                    "success": True,
                    "processing_time": processing_time,
                    "cached_tokens": cached_tokens,
                    "prompt_tokens": prompt_tokens,
                    "response": response_data,
                }
            else:
                error = response.text
                result = {"success": False, "error": error or response.reason or ""}
        except Exception as e:
            result = {"success": False, "error": str(e)}

        return result

    def run_profiling(self):
        results = []

        requests.post(self.flush_url)

        full_tokens = self.generate_random_tokens(self.total_tokens)
        cached_tokens_buffer = []

        for cached_size in self.test_points:
            non_cached_size = self.total_tokens - cached_size

            if cached_size > 0:
                test_tokens = cached_tokens_buffer[:cached_size]
            else:
                test_tokens = []

            if non_cached_size > 0:
                new_tokens = self.generate_random_tokens(non_cached_size)
                test_tokens.extend(new_tokens)

            if len(cached_tokens_buffer) < self.total_tokens:
                cached_tokens_buffer = test_tokens.copy()

            test_prompt = self.token_ids_to_text(test_tokens)

            result = self.request_sglang_process(test_prompt)

            if result["success"]:
                test_result = {
                    "reported_cached_tokens": result["cached_tokens"],
                    "reported_prompt_tokens": result["prompt_tokens"],
                    "reported_cache_hit_rate": result["cached_tokens"]
                    / max(1, result["prompt_tokens"]),
                    "processing_time": result["processing_time"],
                }
                results.append(test_result)
            else:
                print(f"ERROR: {result.get('error', 'UNKNOW ERROR')}")

        log_data = {
            "config": {
                "tokenizer_path": self.args.tokenizer_path,
                "total_tokens": self.args.total_tokens,
                "step_size": self.args.step_size,
                "seed": self.args.seed,
            },
            "results": results,
        }

        log_results(log_data, self.args.log_file)
        print(f"\nresult has saved to {self.args.log_file}")

        print("| cache size | cache hit rate | generate time |")
        print("|------------|-----------|------------|")

        for res in results:
            cache_info = (
                f"{res['reported_cached_tokens']}/{res['reported_prompt_tokens']}"
            )
            hit_rate = f"{res['reported_cache_hit_rate']*100:.2f}%"
            proc_time = f"{res['processing_time']:.4f}"
            print(f"| {cache_info} | {hit_rate} | {proc_time} |")

        return log_data


def main():
    args = parse_args()
    profiler = SGLangCacheProfiler(args)
    profiler.run_profiling()


if __name__ == "__main__":
    main()
