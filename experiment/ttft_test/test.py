import argparse
import asyncio
import json
import os
import queue
import random
import threading
import time
from typing import Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import requests
from tqdm.asyncio import tqdm

from third_party.sglang.python.sglang.bench_serving import (
    RequestFuncOutput,
    get_tokenizer,
    remove_prefix,
)
from third_party.sglang.python.sglang.srt.openai_api.protocol import DepCacheInfo


def llm_generate_sglang(prompt, model, max_tokens=20):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }
    outputs = model.generate(prompt, sampling_params)
    prompt_tokens = outputs["meta_info"]["prompt_tokens"]
    cached_tokens = outputs["meta_info"]["cached_tokens"]
    cache_hit_rate = cached_tokens / prompt_tokens
    return outputs.get("text", "").strip(), prompt_tokens, cached_tokens, cache_hit_rate


def llm_generate_sglang_depattn(prompt, system, context, query, model, max_tokens=20):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }
    depcache_info = DepCacheInfo(system=system, context=context, query=query)
    outputs = model.generate(
        prompt=prompt, sampling_params=sampling_params, depcache_info=depcache_info
    )
    prompt_tokens = outputs["meta_info"]["prompt_tokens"]
    cached_tokens = outputs["meta_info"]["cached_tokens"]
    cache_hit_rate = cached_tokens / prompt_tokens
    return outputs.get("text", "").strip(), prompt_tokens, cached_tokens, cache_hit_rate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Script to benchmark attention algorithm implementations."
    )
    parser.add_argument(
        "--num-clients",
        type=int,
        default=10,
        help="Number of concurrent clients",
    )
    parser.add_argument(
        "--output-length",
        type=int,
        default=64,
        help="Length of each output",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=5,
        help="Number of rounds per client",
    )
    parser.add_argument(
        "--distribution",
        type=str,
        default="poisson",
        choices=["poisson", "uniform"],
        help="Distribution type for request intervals (poisson or uniform)",
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=1.0,
        help="Average number of requests per second",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Server hostname or IP (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=30000,
        help="Server port (default: 30000)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="model path compatible with Hugging Face Transformers",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="multihop_llama3",
        choices=["multihop_llama3", "rgb_llama3"],
        help="Dataset to use for testing",
    )
    parser.add_argument(
        "--use-depattn",
        action="store_true",
        help="Use dependency attention algorithm",
    )
    return parser.parse_args()


def load_dataset(dataset_name):
    dataset_paths = {
        "multihop_llama3": "/home/yujy/rag-cache/depattn/cache/multihop_ent10_pruning30_llama3.json",
        "rgb_llama3": "/home/yujy/rag-cache/depattn/cache/rgb_ent10_pruning30_llama3.json",
    }

    path = dataset_paths.get(dataset_name)
    if not path or not os.path.exists(path):
        raise ValueError(f"Dataset {dataset_name} not found at {path}")

    with open(path, "r") as f:
        data = json.load(f)

    return data


async def async_request_sglang_generate(
    payload,
    url,
    use_depattn=False,
    pbar: Optional[tqdm] = None,
):
    """
    Sends a streaming request to the server. Gathers text token-by-token.
    """
    async with aiohttp.ClientSession() as session:
        headers = {}
        generated_text = ""
        ttft = 0.0
        st = time.perf_counter()
        most_recent_timestamp = st
        output = RequestFuncOutput()

        try:
            async with session.post(url=url, json=payload, headers=headers) as response:
                if response.status == 200:
                    async for chunk_bytes in response.content:
                        chunk_bytes = chunk_bytes.strip()
                        if not chunk_bytes:
                            continue

                        chunk = remove_prefix(chunk_bytes.decode("utf-8"), "data: ")
                        latency = time.perf_counter() - st
                        if chunk == "[DONE]":
                            pass
                        else:
                            data = json.loads(chunk)

                            if data["text"]:
                                timestamp = time.perf_counter()
                                # First token
                                if ttft == 0.0:
                                    ttft = time.perf_counter() - st
                                    output.ttft = ttft

                                # Decoding phase
                                else:
                                    output.itl.append(timestamp - most_recent_timestamp)

                                most_recent_timestamp = timestamp
                                generated_text = data["text"]

                    output.generated_text = generated_text
                    output.success = True
                    output.latency = latency

                    # Add cache performance metrics
                    if "meta_info" in data:
                        output.prompt_tokens = data["meta_info"].get("prompt_tokens", 0)
                        output.cached_tokens = data["meta_info"].get("cached_tokens", 0)
                        if output.prompt_tokens > 0:
                            output.cache_hit_rate = (
                                output.cached_tokens / output.prompt_tokens
                            )
                        else:
                            output.cache_hit_rate = 0
                else:
                    output.error = response.reason or ""
                    output.success = False
        except Exception as e:
            output.success = False
            output.error = str(e)
            print(f"Request failed: {e}")

    if pbar:
        pbar.update(1)
    return output


def gen_payload(item, output_len, use_depattn=False):
    if use_depattn:
        # For dependency attention
        payload = {
            "text": item["prompt"],
            "system": item.get("system", ""),
            "context": item.get("context", ""),
            "query": item.get("query", ""),
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
                "stop": [
                    "<|im_end|>",
                    "<|eot_id|>",
                    "<|end_of_text|>",
                    "<|endoftext|>",
                ],
            },
            "stream": True,
            "use_depattn": True,
        }
    else:
        # For base attention
        payload = {
            "text": item["prompt"],
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
                "stop": [
                    "<|im_end|>",
                    "<|eot_id|>",
                    "<|end_of_text|>",
                    "<|endoftext|>",
                ],
            },
            "stream": True,
            "lora_path": "",
            "return_logprob": False,
            "logprob_start_len": -1,
            "use_depattn": False,
        }
    return payload


class ReadyQueue:

    def __init__(self, init_requests=None, policy="random"):
        self.lock = threading.Lock()
        self.requests = init_requests or []
        self.policy = policy

    def append(self, item):
        with self.lock:
            self.requests.append(item)

    def pop(self):
        with self.lock:
            if not self.requests:
                return None
            if self.policy == "random":
                index = random.randrange(len(self.requests))
                return self.requests.pop(index)
            elif self.policy == "fifo":
                return self.requests.pop(0)
            else:
                # todo, varying thinking time of clients
                raise ValueError(f"{self.policy} not implemented")


class AttentionBenchmark:
    def __init__(self, args):
        # Construct the base URL for requests
        self.url = f"http://{args.host}:{args.port}/generate"

        self.use_depattn = args.use_depattn
        self.distribution = args.distribution
        self.request_rate = args.request_rate
        self.start_time = None
        self.finished_time = None
        self.output_length = args.output_length
        self.num_rounds = args.num_rounds

        # Load the dataset
        self.dataset = load_dataset(args.dataset)
        num_samples = min(len(self.dataset), args.num_clients * args.num_rounds)
        self.dataset = random.sample(self.dataset, num_samples)

        init_requests = [
            (i, gen_payload(self.dataset[i], args.output_length, self.use_depattn))
            for i in range(min(args.num_clients, len(self.dataset)))
        ]

        self.ready_queue = ReadyQueue(init_requests=init_requests)
        self.dataset = self.dataset[args.num_clients :]

        self.response_queue = queue.Queue()
        total_requests = min(
            len(self.dataset) + args.num_clients, args.num_clients * args.num_rounds
        )
        self.pbar = tqdm(total=total_requests)

        self.performance_metrics = {
            "ttft": [],
            "latency": [],
            "prompt_tokens": [],
            "cached_tokens": [],
            "cache_hit_rate": [],
        }

    async def handle_request(self, item):
        try:
            client_id, payload = item
            response = await async_request_sglang_generate(
                payload, self.url, self.use_depattn, self.pbar
            )
            if self.pbar.n == self.pbar.total:
                self.finished_time = time.time()
            self.response_queue.put((client_id, response))
        except Exception as e:
            print(f"Request failed: {e}")

    def request_sender(self):
        async def request_loop():
            while True:
                # Calculate distributed wait time
                if self.distribution == "poisson":
                    sleep_time = random.expovariate(self.request_rate)
                elif self.distribution == "uniform":
                    avg_interval = (
                        1.0 / self.request_rate if self.request_rate > 0 else 1.0
                    )
                    sleep_time = random.uniform(0, 2 * avg_interval)
                else:
                    raise ValueError("Invalid distribution type")
                await asyncio.sleep(sleep_time)

                new_request = self.ready_queue.pop()
                # Submit async request
                if new_request:
                    asyncio.create_task(self.handle_request(new_request))
                else:
                    if self.pbar.n == self.pbar.total:
                        break

        # Create and run the event loop for asynchronous requests
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(request_loop())
        loop.close()

    def response_handler(self):
        client_rounds = {}  # Track each client's rounds

        while True:
            try:
                client_id, response = self.response_queue.get(timeout=10)

                if not response.success:
                    print(f"Request failed with error: {response.error}")
                    continue

                # Update round count for this client
                client_rounds[client_id] = client_rounds.get(client_id, 0) + 1

                # Record metrics
                self.performance_metrics["ttft"].append(response.ttft)
                self.performance_metrics["latency"].append(response.latency)

                # Record cache metrics if available
                if hasattr(response, "prompt_tokens"):
                    self.performance_metrics["prompt_tokens"].append(
                        response.prompt_tokens
                    )
                if hasattr(response, "cached_tokens"):
                    self.performance_metrics["cached_tokens"].append(
                        response.cached_tokens
                    )
                if hasattr(response, "cache_hit_rate"):
                    self.performance_metrics["cache_hit_rate"].append(
                        response.cache_hit_rate
                    )

                # Schedule next round if needed
                if client_rounds[client_id] < self.num_rounds and self.dataset:
                    next_item = self.dataset.pop(0) if self.dataset else None
                    if next_item:
                        self.ready_queue.append(
                            (
                                client_id,
                                gen_payload(
                                    next_item, self.output_length, self.use_depattn
                                ),
                            )
                        )
            except queue.Empty:
                if self.pbar.n == self.pbar.total:
                    break

    def run(self):
        request_thread = threading.Thread(target=self.request_sender, daemon=True)
        response_thread = threading.Thread(target=self.response_handler, daemon=True)

        self.start_time = time.time()
        request_thread.start()
        response_thread.start()

        request_thread.join()
        response_thread.join()

        self.pbar.close()
        self.print_metrics()
        return self.performance_metrics

    def print_metrics(self):
        attn_type = "Dependency Attention" if self.use_depattn else "Base Attention"
        print(f"\n===== {attn_type} Benchmark Results =====")
        print(
            f"Total requests: {len(self.performance_metrics['ttft'])} at {self.request_rate} requests per second"
        )

        # Performance metrics
        if self.performance_metrics["ttft"]:
            print(f"Average TTFT: {np.mean(self.performance_metrics['ttft']):.4f} s")
            print(f"Median TTFT: {np.median(self.performance_metrics['ttft']):.4f} s")

        if self.performance_metrics["latency"]:
            print(
                f"Average latency: {np.mean(self.performance_metrics['latency']):.4f} s"
            )
            print(
                f"Median latency: {np.median(self.performance_metrics['latency']):.4f} s"
            )

        # Cache metrics
        if self.performance_metrics["cache_hit_rate"]:
            print(
                f"Average cache hit rate: {np.mean(self.performance_metrics['cache_hit_rate']) * 100:.2f}%"
            )

        # Throughput
        throughput = self.pbar.total / (self.finished_time - self.start_time)
        print(f"Throughput: {throughput:.2f} requests per second")


def run_benchmark_comparison(args):
    """Run benchmarks for both base attention and dependency attention for comparison."""
    results = {}

    # Run with base attention first
    print("\n\n====== Running benchmark with Base Attention ======")
    base_args = args
    base_args.use_depattn = False
    benchmarker = AttentionBenchmark(base_args)
    results["base"] = benchmarker.run()

    # Flush cache between tests
    flush_cache_url = f"http://{args.host}:{args.port}/flush_cache"
    try:
        requests.post(flush_cache_url)
        print("\nCache flushed between tests.")
    except Exception as e:
        print(f"\nWarning: Could not flush cache: {e}")

    # Run with dependency attention
    print("\n\n====== Running benchmark with Dependency Attention ======")
    depattn_args = args
    depattn_args.use_depattn = True
    benchmarker = AttentionBenchmark(depattn_args)
    results["depattn"] = benchmarker.run()

    # Compare results
    print("\n\n====== Performance Comparison ======")

    # TTFT comparison
    base_ttft = np.mean(results["base"]["ttft"])
    depattn_ttft = np.mean(results["depattn"]["ttft"])
    ttft_improvement = ((base_ttft - depattn_ttft) / base_ttft) * 100
    print(
        f"TTFT: Base = {base_ttft:.4f}s, DepAttn = {depattn_ttft:.4f}s "
        f"({ttft_improvement:.2f}% {'improvement' if ttft_improvement > 0 else 'slower'})"
    )

    # Latency comparison
    base_latency = np.mean(results["base"]["latency"])
    depattn_latency = np.mean(results["depattn"]["latency"])
    latency_improvement = ((base_latency - depattn_latency) / base_latency) * 100
    print(
        f"Latency: Base = {base_latency:.4f}s, DepAttn = {depattn_latency:.4f}s "
        f"({latency_improvement:.2f}% {'improvement' if latency_improvement > 0 else 'slower'})"
    )

    # Cache hit rate comparison
    if results["base"]["cache_hit_rate"] and results["depattn"]["cache_hit_rate"]:
        base_hit_rate = np.mean(results["base"]["cache_hit_rate"]) * 100
        depattn_hit_rate = np.mean(results["depattn"]["cache_hit_rate"]) * 100
        hit_rate_diff = depattn_hit_rate - base_hit_rate
        print(
            f"Cache Hit Rate: Base = {base_hit_rate:.2f}%, DepAttn = {depattn_hit_rate:.2f}% "
            f"({hit_rate_diff:.2f}% {'improvement' if hit_rate_diff > 0 else 'reduction'})"
        )

    # Save results to file
    output_file = f"benchmark_results_{args.dataset}_{args.request_rate}rps.json"
    with open(output_file, "w") as f:
        json.dump(
            {
                "base_attention": {
                    "ttft_mean": float(base_ttft),
                    "ttft_median": float(np.median(results["base"]["ttft"])),
                    "latency_mean": float(base_latency),
                    "latency_median": float(np.median(results["base"]["latency"])),
                    "cache_hit_rate": (
                        float(base_hit_rate)
                        if results["base"]["cache_hit_rate"]
                        else None
                    ),
                },
                "dep_attention": {
                    "ttft_mean": float(depattn_ttft),
                    "ttft_median": float(np.median(results["depattn"]["ttft"])),
                    "latency_mean": float(depattn_latency),
                    "latency_median": float(np.median(results["depattn"]["latency"])),
                    "cache_hit_rate": (
                        float(depattn_hit_rate)
                        if results["depattn"]["cache_hit_rate"]
                        else None
                    ),
                },
                "improvements": {
                    "ttft_improvement": float(ttft_improvement),
                    "latency_improvement": float(latency_improvement),
                    "cache_hit_rate_improvement": (
                        float(hit_rate_diff)
                        if results["base"]["cache_hit_rate"]
                        else None
                    ),
                },
                "config": {
                    "dataset": args.dataset,
                    "request_rate": args.request_rate,
                    "num_clients": args.num_clients,
                    "output_length": args.output_length,
                },
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    args = parse_args()

    if args.use_depattn:
        AttentionBenchmark(args).run()
    else:
        run_benchmark_comparison(args)
