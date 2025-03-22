import argparse
import asyncio
import json
import os
import queue
import random
import threading
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm

import third_party.sglang.python.sglang as sgl
from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from third_party.sglang.python.sglang.bench_serving import RequestFuncOutput
from third_party.sglang.python.sglang.srt.entrypoints.engine import Engine
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
from utils import get_date_now, read_json

preamble, query = None, None


def set_preamble_query(model_name):
    global preamble, query
    if "llama" in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in model_name.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError


class DepCacheInfo(BaseModel):
    system: str
    context: Union[str, List[List[str]]]
    query: str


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
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="model path compatible with Hugging Face Transformers",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="multihop_llama3",
        help="Dataset to use for testing",
    )
    parser.add_argument(
        "--use-depattn",
        action="store_true",
        help="Use dependency attention algorithm (default: False).",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output file to save results (JSON format)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Log file to append results",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="gpu id",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=31000,
        help="port id",
    )
    parser.add_argument(
        "--ent",
        type=int,
        default=-1,
        help="context num",
    )
    parser.add_argument(
        "--mem",
        type=float,
        default=0.9,
        help="GPU memory usage",
    )
    parser.add_argument(
        "--cache-policy",
        type=str,
        default="lru",
        help="cache repleament policy",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=3,
        help="scheduler look ahead size",
    )
    parser.add_argument(
        "--kv-mem-size",
        type=float,
        default=-1,
        help="kv cache memory size",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="whether shuffle the dataset",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="max running request num",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="fifo",
        help="read queue",
    )
    parser.add_argument(
        "--disable-dummy-request",
        action="store_true",
        help="disable dummy request optim",
    )
    return parser.parse_args()


async def async_generate_with_engine(
    llm: Engine,
    payload,
    pbar: Optional[tqdm] = None,
):
    """
    Generates text using sglang Engine.
    """
    prompt = payload["text"]
    sampling_params = payload["sampling_params"]
    depcache_info = None
    if "depcache_info" in payload:
        depcache_info = DepCacheInfo(
            system=payload["depcache_info"]["system"],
            context=payload["depcache_info"]["context"],
            query=payload["depcache_info"]["query"],
        )

    st = time.perf_counter()
    generated_text = ""
    ttft = 0.0
    output = RequestFuncOutput()
    most_recent_timestamp = st

    try:
        result = await llm.async_generate(
            prompt, sampling_params, stream=True, depcache_info=depcache_info
        )
        async for x in result:
            text = x["text"]
            meta_info = x["meta_info"]
            # print(f"{text=}")
            # print(f"{meta_info=}")

            timestamp = time.perf_counter()
            latency = timestamp - st

            # First token
            if ttft == 0.0:
                ttft = timestamp - st
            # Decoding phase
            else:
                output.itl.append(timestamp - most_recent_timestamp)
                most_recent_timestamp = timestamp

            generated_text = text

        output.prompt_tokens = meta_info["prompt_tokens"]
        output.cached_tokens = meta_info["cached_tokens"]

        output.cache_hit_rate = (
            output.cached_tokens / output.prompt_tokens
            if output.prompt_tokens > 0
            else 0
        )

        output.generated_text = generated_text
        output.latency = latency
        output.ttft = ttft
        output.success = True

    except Exception as e:
        output.error = str(e)
        print(f"Error processing response: {e}")

    if pbar:
        pbar.update(1)
    return output


def gen_payload(item, output_len, use_depattn=False):
    question = item["question"]
    context = item["context"]
    context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
    query_ = query.format(question=question)
    prompt = preamble + context_str + query_

    # For base attention
    payload = {
        "text": prompt,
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
        # "stream": True,
        # "lora_path": "",
        # "return_logprob": False,
        # "logprob_start_len": -1,
    }

    if use_depattn:
        # For dependency attention
        payload.update(
            {
                "depcache_info": {
                    "system": preamble,
                    "context": context,
                    "query": query_,
                },
            }
        )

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


def load_dataset(path, ent):

    dataset = read_json(path)

    if ent == -1:
        return dataset

    for item in dataset:
        item["context"] = item["context"][:ent]

    return dataset


class AttentionBenchmark:
    def __init__(self, args, llm: Engine):
        self.use_depattn = args.use_depattn
        self.distribution = args.distribution
        self.request_rate = args.request_rate
        self.start_time = None
        self.finished_time = None
        self.output_length = args.output_length
        self.num_rounds = args.num_rounds
        self.output_file = args.output_file
        self.log_file = args.log_file
        self.dataset_name = args.dataset

        self.llm = llm
        self.cache_policy = args.cache_policy
        self.kv_mem_size = args.kv_mem_size

        # Load the dataset
        self.dataset = load_dataset(args.dataset, args.ent)

        random.seed(2000)

        if args.random:
            print(f"shuffle the dataset!")
            random.shuffle(self.dataset)

        num_samples = min(len(self.dataset), args.num_clients * args.num_rounds)
        self.dataset = self.dataset[:num_samples]

        init_requests = [
            (i, gen_payload(self.dataset[i], args.output_length, self.use_depattn))
            for i in range(min(args.num_clients, len(self.dataset)))
        ]

        self.ready_queue = ReadyQueue(init_requests=init_requests, policy=args.policy)
        # self.dataset = self.dataset[args.num_clients :]

        self.response_queue = queue.Queue()
        total_requests = min(len(self.dataset), args.num_clients * args.num_rounds)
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
            response = await async_generate_with_engine(self.llm, payload, self.pbar)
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

                if len(self.performance_metrics["cache_hit_rate"]) % 10 == 0:
                    self.print_metrics()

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

        # Save metrics to file if specified
        if self.output_file:
            self.save_metrics(self.output_file)

        # Log metrics to log file if specified
        if self.log_file:
            self.log_metrics_to_file(self.log_file)

        return self.performance_metrics

    def print_metrics(self):
        # attn_type = "Dependency Attention" if self.use_depattn else "Base Attention"
        print(f"\n===== Benchmark Results =====")
        print(f"Dataset: {self.dataset_name}")
        print(f"Time: {get_date_now()}")
        print(f"Distribution: {self.distribution}")
        # print(f"Request Rate: {self.request_rate} requests per second")
        # print(
        #     f"Total requests: {len(self.performance_metrics['ttft'])} at {self.request_rate} req/s"
        # )

        # Performance metrics
        if self.performance_metrics["ttft"]:
            print(f"Average TTFT: {np.mean(self.performance_metrics['ttft']):.4f} s")
            # print(f"Median TTFT: {np.median(self.performance_metrics['ttft']):.4f} s")
        # Throughput
        # throughput = self.pbar.total / (self.finished_time - self.start_time)
        # print(f"Throughput: {throughput:.2f} requests per second")

        # if self.performance_metrics["latency"]:
        #     print(
        #         f"Average latency: {np.mean(self.performance_metrics['latency']):.4f} s"
        #     )
        #     print(
        #         f"Median latency: {np.median(self.performance_metrics['latency']):.4f} s"
        #     )
        print(f"KV memory size: {self.kv_mem_size}")

        print(f"Cache Policy: {self.cache_policy}")

        # Cache metrics
        if self.performance_metrics["cache_hit_rate"]:
            print(
                f"Average cache hit rate: {np.mean(self.performance_metrics['cache_hit_rate'])}"
            )

    def save_metrics(self, output_file):
        """Save metrics to JSON file"""
        metrics_data = {
            "attention_type": "depattn" if self.use_depattn else "selfattn",
            "metrics": {
                "ttft_mean": float(np.mean(self.performance_metrics["ttft"])),
                "ttft_median": float(np.median(self.performance_metrics["ttft"])),
                "latency_mean": float(np.mean(self.performance_metrics["latency"])),
                "latency_median": float(np.median(self.performance_metrics["latency"])),
                "throughput": self.pbar.total / (self.finished_time - self.start_time),
            },
            "config": {
                "dataset": self.dataset_name,
                "distribution": self.distribution,
                "request_rate": self.request_rate,
                "num_clients": args.num_clients,
                "output_length": self.output_length,
                "kv_mem_size": self.kv_mem_size,
                "kv_mem_size": self.kv_mem_size,
                "cache_policy": self.cache_policy,
            },
        }

        # Add cache metrics if available
        if self.performance_metrics["cache_hit_rate"]:
            metrics_data["metrics"]["cache_hit_rate"] = float(
                np.mean(self.performance_metrics["cache_hit_rate"])
            )

        with open(output_file, "a") as f:
            f.write(json.dumps(metrics_data) + "\n")

        print(f"\nResults saved to {output_file}")

    def log_metrics_to_file(self, log_file):
        """Append metrics to a log file in the format expected by the plotting script"""
        # Calculate metrics
        ttft_median = np.median(self.performance_metrics["ttft"])
        ttft_mean = np.mean(self.performance_metrics["ttft"])
        throughput = self.pbar.total / (self.finished_time - self.start_time)
        avg_cache_hit_rate = np.mean(self.performance_metrics["cache_hit_rate"])

        log_entry = (
            f"\n===== {'Dependency' if self.use_depattn else 'Base'} Attention Benchmark Results =====\n"
            # f"Dataset: {self.dataset_name}\n"
            # f"Distribution: {self.distribution}\n"
            # f"Request Rate: {self.request_rate} requests per second\n"
            # f"Median TTFT: {ttft_median:.4f} s\n"
            f"Time: {get_date_now()}\n"
            f"Average TTFT: {ttft_mean:.4f} s\n"
            f"Throughput: {throughput:.2f} requests per second\n"
            f"KV memory size: {self.kv_mem_size}\n"
            f"Average cache hit rate: {avg_cache_hit_rate:.4f} \n"
            f"Cache policy: {self.cache_policy} \n"
            f"--------------------------------------------------------\n"
        )

        # Append to log file
        with open(log_file, "a") as f:
            f.write(log_entry)

        print(f"Results appended to {log_file}")


def load_sglang(args):
    server_args = ServerArgs(
        model_path=args.model,
        port=args.port,
        host="127.0.0.1",
        device="cuda",
        tp_size=1,
        base_gpu_id=args.device,
        chunked_prefill_size=20000,
        mem_fraction_static=args.mem,
        log_level="info",
        disable_overlap_schedule=True,
        # enable_hierarchical_cache=True,
        cache_policy=args.cache_policy,
        schedule_policy="fcfs",
        window_size=args.window_size,
        kv_mem_size=args.kv_mem_size,
        enable_metrics=True,
        max_running_requests=args.batch_size,
        disable_dummy_request=args.disable_dummy_request,
    )

    return sgl.Engine(server_args=server_args)


if __name__ == "__main__":
    args = parse_args()
    set_preamble_query(args.model)

    print(f"{args=}")

    llm = load_sglang(args)
    AttentionBenchmark(args, llm).run()
