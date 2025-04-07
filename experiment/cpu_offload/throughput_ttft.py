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
from filelock import FileLock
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

random.seed(2000)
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
    id: int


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
        default=1,
        help="Length of each output",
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
        "--device", type=int, nargs="+", default=[0], help="List of device IDs"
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
    parser.add_argument(
        "--jump-forward",
        action="store_true",
        help="jump forward computation",
    )
    parser.add_argument(
        "--req-num",
        type=int,
        default=-1,
        help="the num of request",
    )
    parser.add_argument(
        "--req-dist",
        type=str,
        default="uniform",
        choices=["original", "uniform", "zipf", "temporal"],
        help="disable dummy request optim",
    )
    # config for req dist
    parser.add_argument(
        "--zipf-alpha",
        type=float,
        default=1.2,
        help="zipf alpha",
    )
    parser.add_argument(
        "--temp-ratio",
        type=float,
        default=0.8,
        help="locaility of temporal request distribution",
    )
    parser.add_argument(
        "--temp-window",
        type=int,
        default=100,
        help="window size of temporal request distribution",
    )
    parser.add_argument(
        "--hist-weight",
        type=float,
        default=0.5,
        help="hist weight for future cache algo.",
    )
    parser.add_argument(
        "--future-weight",
        type=float,
        default=0.5,
        help="future weight for future cache algo.",
    )
    parser.add_argument(
        "--enable-cpu-compute",
        action="store_true",
        help="enable kv cache compute in CPU.",
    )

    parser.add_argument(
        "--time-per-token",
        type=float,
        default=0,
        help="time of prefill one token on CPU.",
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
            id=payload["depcache_info"]["id"],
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
                    "id": item["id"],
                },
            }
        )

    return payload


class ReadyQueue:

    def __init__(self, init_requests=None, policy="fifo"):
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


from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)


class AttentionBenchmark:
    def __init__(self, args, llm: Engine):
        self.use_depattn = args.use_depattn
        self.distribution = args.distribution
        self.request_rate = args.request_rate
        self.start_time = None
        self.finished_time = None
        self.output_length = args.output_length
        assert self.output_length <= 1
        self.output_file = args.output_file
        self.log_file = args.log_file
        self.dataset_name = args.dataset

        self.llm = llm
        # server info
        self.cache_policy = args.cache_policy
        self.kv_mem_size = args.kv_mem_size
        self.batch_size = args.batch_size
        self.disable_dummy_request = args.disable_dummy_request

        # config for request distribution
        self.req_num = args.req_num
        self.req_dist = args.req_dist
        self.temp_window = args.temp_window
        self.temp_ratio = args.temp_ratio
        self.zipf_alpha = args.zipf_alpha
        self.window_size = args.window_size
        self.hist_weight = args.hist_weight
        self.future_weight = args.future_weight

        # file lock
        self.loglock = FileLock("log.lock")
        self.simpleloglock = FileLock("log_simple.lock")
        self.resultlock = FileLock("result.lock")

        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=args.model, use_fast=False
        )

        # Load the dataset
        self.dataset = load_dataset(args.dataset, args.ent)

        old_dataset_len = len(self.dataset)
        for item in self.dataset:
            assert item
        # generate specify request distibution
        print(f"{self.req_dist=}")
        if self.req_dist != "original":
            self.dataset = self.generate_req_dist(self.dataset)
        else:
            self.req_num = len(self.dataset)
            print(f"{self.req_num=}")

        dataset_ids = [item["id"] for item in self.dataset]
        print(f"{dataset_ids=}")

        new_dataset_len = len(self.dataset)

        print(f"################ Datatset info")
        print(f"old dataset {old_dataset_len=}")
        print(f"new dataset {new_dataset_len=}")

        init_requests = [
            gen_payload(item, args.output_length, self.use_depattn)
            for item in self.dataset
        ]

        token_lens = [
            len(self.tokenizer.encode(item["text"], add_special_tokens=False))
            for item in init_requests
        ]
        print(f"avg prompt len {np.average(token_lens):.3f}")
        print(f"max prompt len {max(token_lens):.3f}")
        print(f"min prompt len {max(token_lens):.3f}")
        print(f"#############################")

        self.ready_queue = ReadyQueue(init_requests=init_requests, policy=args.policy)

        self.response_queue = queue.Queue()
        total_requests = len(self.dataset)
        self.pbar = tqdm(total=total_requests)

        self.performance_metrics = {
            "ttft": [],
            "latency": [],
            "prompt_tokens": [],
            "cached_tokens": [],
            "cache_hit_rate": [],
        }

    def generate_req_dist(self, dataset):

        random.seed(2000)

        if self.req_num == -1:
            return dataset

        data_size = len(dataset)

        if self.req_dist == "zipf":
            raw = np.random.zipf(self.zipf_alpha, self.req_num)
            req_ids = [x % data_size for x in raw]
        elif self.req_dist == "uniform":
            req_ids = [random.randint(0, data_size - 1) for _ in range(self.req_num)]
        elif self.req_dist == "temporal":
            history = []
            req_ids = []
            for _ in range(self.req_num):
                if history and random.random() < self.temp_ratio:
                    # 从最近访问的滑动窗口中采样
                    req_ids.append(random.choice(history[-self.temp_window :]))
                else:
                    item = random.randint(0, data_size - 1)
                    req_ids.append(item)
                history.append(req_ids[-1])
        else:
            raise NotImplementedError

        assert len(req_ids) == self.req_num
        assert min(req_ids) >= 0
        assert max(req_ids) < data_size

        new_dataset = [dataset[id] for id in req_ids]
        return new_dataset

    async def handle_request(self, payload):
        try:
            start_time = time.time()
            response = await async_generate_with_engine(self.llm, payload, self.pbar)
            if self.pbar.n == self.pbar.total:
                self.finished_time = time.time()
            end_time = time.time()
            # print(f"{start_time=:.3f}, {end_time=:.3f}, {response.ttft=:.3f}, {response.latency=:.3f}")
            self.response_queue.put(response)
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

        while True:
            try:
                response = self.response_queue.get(timeout=10)

                if not response.success:
                    print(f"Request failed with error: {response.error}")
                    continue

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

                print(
                    f"{response.prompt_tokens=}, {response.cached_tokens=}, {response.cache_hit_rate=}"
                )

                self.print_metrics()
                # if len(self.performance_metrics["cache_hit_rate"]) % 10 == 0:
                #     self.print_metrics()

            except queue.Empty:
                if self.pbar.n == self.pbar.total:
                    break

    def debug(self):
        payload = gen_payload(self.dataset[0], 1, True)
        prompt = payload["text"]
        sampling_params = payload["sampling_params"]
        depcache_info = None
        if "depcache_info" in payload:
            depcache_info = DepCacheInfo(
                system=payload["depcache_info"]["system"],
                context=payload["depcache_info"]["context"],
                query=payload["depcache_info"]["query"],
            )

        print(f"async_generate_with_engine process {payload.keys()}")
        print(f"{prompt[:100]=}")
        print(f"{sampling_params=}")
        print(f"{depcache_info is not None=}")

        result = llm.generate(prompt, sampling_params, depcache_info=depcache_info)
        print(f"generate {result=}")

    def run(self):
        # self.debug()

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
        print(
            f"req_num:{self.req_num}, req_dist: {self.req_dist}, req_rate: {self.request_rate}, zipf_alpha: {self.zipf_alpha}, window_size: {self.window_size}, temp_window: {self.temp_window}, temp_ratio: {self.temp_ratio}, hist_weight: {self.hist_weight}, future_weight: {self.future_weight}\n"
        )

        # print(f"Request Rate: {self.request_rate} requests per second")
        # print(
        #     f"Total requests: {len(self.performance_metrics['ttft'])} at {self.request_rate} req/s"
        # )

        # Performance metrics
        if self.performance_metrics["ttft"]:
            # print(f"{len(self.performance_metrics['ttft'])=}")
            # print(f"{self.performance_metrics['ttft']=}")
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

        all_cache_hit_rate = self.performance_metrics["cache_hit_rate"]
        all_ttft = self.performance_metrics["ttft"]

        all_ttft = [round(x, 4) for x in all_ttft]
        all_cache_hit_rate = [round(x, 4) for x in all_cache_hit_rate]

        metrics_data = {
            "attention_type": "depattn" if self.use_depattn else "selfattn",
            "metrics": {
                "ttft_mean": float(np.mean(self.performance_metrics["ttft"])),
                # "ttft_median": float(np.median(self.performance_metrics["ttft"])),
                "latency_mean": float(np.mean(self.performance_metrics["latency"])),
                # "latency_median": float(np.median(self.performance_metrics["latency"])),
                "throughput": self.pbar.total / (self.finished_time - self.start_time),
                "cache_hit_rate_mean": float(
                    np.mean(self.performance_metrics["cache_hit_rate"])
                ),
                "all_cache_hit_rate": all_cache_hit_rate,
                "all_ttft": all_ttft,
            },
            "config": {
                "cache_policy": self.cache_policy,
                "request_rate": self.request_rate,
                "batch_size": self.batch_size,
                "dataset": self.dataset_name,
                "distribution": self.distribution,
                "output_length": self.output_length,
                "kv_mem_size": self.kv_mem_size,
                "req_num": self.req_num,
                "req_dist": self.req_dist,
                "zipf_alpha": self.zipf_alpha,
                "temp_ratio": self.temp_ratio,
                "temp_window": self.temp_window,
            },
        }

        # Add cache metrics if available
        if self.performance_metrics["cache_hit_rate"]:
            metrics_data["metrics"]["cache_hit_rate"] = float(
                np.mean(self.performance_metrics["cache_hit_rate"])
            )

        with self.resultlock:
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
            # f"\n===== {'Dependency' if self.use_depattn else 'Base'} Attention Benchmark Results =====\n"
            # f"Dataset: {self.dataset_name}\n"
            # f"Distribution: {self.distribution}\n"
            # f"Request Rate: {self.request_rate} requests per second\n"
            # f"Median TTFT: {ttft_median:.4f} s\n"
            f"\nTime: {get_date_now()}\n"
            f"avg_ttft {ttft_mean}, batch_size: {self.batch_size},  disable_dummy_request: {self.disable_dummy_request}, {throughput:.2f} req/s\n"
            f"zipf_alpha: {self.zipf_alpha}, temp_window: {self.temp_window}, temp_ratio: {self.temp_ratio}, hist_weight: {self.hist_weight}, future_weight: {self.future_weight}\n"
            # f"Throughput: {throughput:.2f} requests per second\n"
            # f"KV memory size: {self.kv_mem_size}\n"
            # f"Average cache hit rate: {avg_cache_hit_rate:.4f} \n"
            # f"Cache policy: {self.cache_policy} \n"
            # f"Average cache hit rate:  \n"
            f"req_num:{self.req_num}, window_size: {self.window_size}\n"
            f"{self.req_dist}, {self.kv_mem_size}G, {self.cache_policy}, {avg_cache_hit_rate:.4f}\n"
            # f"kv_mem_size: {self.kv_mem_size}, req_dist: {self.req_dist}, {self.cache_policy}: {avg_cache_hit_rate:.4f}\n"
            f"--------------------------------------------------------\n"
        )

        log_entry_simple = (
            f"\navg_ttft {ttft_mean},  {self.req_dist}, {self.kv_mem_size}G, {self.cache_policy}, {avg_cache_hit_rate:.4f}, req_num:{self.req_num}, req_rate:{self.request_rate}, bs:{self.batch_size}\n"
            f"window_size: {self.window_size}, temp_window: {self.temp_window}, temp_ratio: {self.temp_ratio}, hist_weight: {self.hist_weight}, future_weight: {self.future_weight}, {get_date_now()}\n"
        )

        # Append to log file
        with self.loglock:
            with open(log_file, "a") as f:
                f.write(log_entry)
        print(f"log save to {log_file}")

        log_file_simple = log_file[:-4] + "_simple.log"
        with self.simpleloglock:
            with open(log_file_simple, "a") as f:
                f.write(log_entry_simple)

        print(f"log save to {log_file_simple}")


def load_sglang(args):
    server_args = ServerArgs(
        model_path=args.model,
        port=args.port,
        host="127.0.0.1",
        device="cuda",
        tp_size=len(args.device),
        base_gpu_id=args.device[0],
        chunked_prefill_size=20000,
        context_length=20000,
        mem_fraction_static=args.mem,
        log_level="info",
        disable_overlap_schedule=True,
        # enable_hierarchical_cache=True,
        cache_policy=args.cache_policy,
        schedule_policy="fcfs",
        window_size=args.window_size,
        kv_mem_size=args.kv_mem_size,
        # enable_metrics=True,
        max_running_requests=args.batch_size,
        disable_dummy_request=args.disable_dummy_request,
        jump_forward=args.jump_forward,
        hist_weight=args.hist_weight,
        future_weight=args.future_weight,
        enable_cpu_compute=args.enable_cpu_compute,
        time_per_token=args.time_per_token,
        # attention_backend="triton",
        # choices=["flashinfer", "triton", "torch_native"],
    )

    return sgl.Engine(server_args=server_args)


if __name__ == "__main__":
    args = parse_args()
    set_preamble_query(args.model)

    print(f"{args=}")

    llm = load_sglang(args)
    AttentionBenchmark(args, llm).run()
