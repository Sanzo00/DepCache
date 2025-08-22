import argparse
import json
import time
from datetime import datetime

import numpy as np
from tqdm import tqdm
from tqdm.asyncio import tqdm
from transformers import AutoTokenizer

import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.server_args import ServerArgs


def parse_args():
    parser = argparse.ArgumentParser(description="Profiler ")
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="gpu id",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=35000,
        help="port",
    )
    parser.add_argument(
        "--model",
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
        default="./sglang_cache_metrics.jsonl",
        help="result, will be used by PGDSFRadixCache",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed (default 42)",
    )
    parser.add_argument(
        "--flush-token-limit",
        type=int,
        default=10000,
        help=" flushing the kv cache memory when generate token exceed flush_token_limit",
    )
    return parser.parse_args()


def log_results(data, file_path):
    data["timestamp"] = datetime.now().isoformat()
    with open(file_path, "a") as f:
        f.write(json.dumps(data) + "\n")


class SGLangCacheProfiler:
    def __init__(self, args):
        self.args = args

        np.random.seed(args.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        print(f"Have load tokenizer: {args.model}")
        print(f"size of vocab: {len(self.tokenizer.get_vocab())}")

        self.total_tokens = args.total_tokens
        self.step_size = args.step_size

        self.test_points = list(
            range(0, self.total_tokens + self.step_size, self.step_size)
        )
        if self.test_points[-1] > self.total_tokens:
            self.test_points[-1] = self.total_tokens

        self.results = []
        self.flush_token_limit = args.flush_token_limit

        server_args = ServerArgs(
            model_path=args.model,
            port=args.port,
            host="127.0.0.1",
            device="cuda",
            tp_size=1,
            base_gpu_id=args.device,
            chunked_prefill_size=20000,
            mem_fraction_static=0.9,
            log_level="info",
            disable_overlap_schedule=True,
            disable_dummy_request=True,
            # enable_metrics=True,
            # enable_hierarchical_cache=True,
        )
        self.llm = sgl.Engine(server_args=server_args)

    def generate_random_tokens(self, count):
        vocab_size = len(self.tokenizer.get_vocab())
        token_ids = np.random.randint(1000, min(30000, vocab_size), count).tolist()
        return token_ids

    def token_ids_to_text(self, token_ids):
        return self.tokenizer.decode(token_ids)

    def request_sglang_process(self, prompt=None, input_ids=None):

        sampling_params = {
            "temperature": 0,
            "max_new_tokens": 1,
            # "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
        }

        st = time.perf_counter()
        outputs = self.llm.generate(
            prompt=prompt, sampling_params=sampling_params, input_ids=input_ids
        )
        processing_time = time.perf_counter() - st
        prompt_tokens = outputs["meta_info"]["prompt_tokens"]
        cached_tokens = outputs["meta_info"]["cached_tokens"]
        response_data = outputs["text"]

        result = {
            "processing_time": processing_time,
            "cached_tokens": cached_tokens,
            "prompt_tokens": prompt_tokens,
            "response": response_data,
        }

        return result

    def append_one_result(self, result):

        if not result:

            self.results.append(
                {
                    "reported_cached_tokens": 0,
                    "reported_prompt_tokens": 0,
                    "reported_cache_hit_rate": 0,
                    "processing_time": 0,
                }
            )
        else:
            self.results.append(
                {
                    "reported_cached_tokens": result["cached_tokens"],
                    "reported_prompt_tokens": result["prompt_tokens"],
                    "reported_cache_hit_rate": result["cached_tokens"]
                    / max(1, result["prompt_tokens"]),
                    "processing_time": result["processing_time"],
                }
            )

    def run_profiling(self):
        self.results = []
        self.append_one_result(None)  # append [0, 0]

        full_tokens = self.generate_random_tokens(self.total_tokens)
        print(f"{self.test_points=}")

        for cached_size in tqdm(self.test_points):
            self.llm.tokenizer_manager.flush_cache()
            # [cache_size, 0]
            curr_tokens = full_tokens[:cached_size]
            if len(curr_tokens) > 0:
                # prompt = self.token_ids_to_text(curr_tokens)
                # result = self.request_sglang_process(prompt)
                result = self.request_sglang_process(input_ids=curr_tokens)

                self.append_one_result(result)

            first_token = set()
            curr_tokens_num = cached_size

            for i, uncache_size in enumerate(self.test_points):

                if uncache_size == 0 or cached_size + uncache_size > self.total_tokens:
                    continue

                if curr_tokens_num + uncache_size >= self.flush_token_limit:
                    print(
                        f"### cache usage: {curr_tokens_num}/{self.flush_token_limit}, need {uncache_size} tokens, flush_cache..."
                    )
                    self.llm.tokenizer_manager.flush_cache()
                    if len(curr_tokens) > 0:
                        self.request_sglang_process(input_ids=curr_tokens)
                    first_token = set()
                    curr_tokens_num = cached_size

                curr_tokens_num += uncache_size

                while True:
                    uncache_tokens = self.generate_random_tokens(uncache_size)
                    if uncache_tokens[0] not in first_token:
                        break
                first_token.add(uncache_tokens[0])
                all_tokens = curr_tokens + uncache_tokens
                assert len(all_tokens) == cached_size + uncache_size
                # prompt = self.token_ids_to_text(all_tokens)
                # result = self.request_sglang_process(prompt)
                result = self.request_sglang_process(input_ids=all_tokens)

                self.append_one_result(result)

        log_data = {
            "config": {
                "model": self.args.model,
                "total_tokens": self.args.total_tokens,
                "step_size": self.args.step_size,
                "seed": self.args.seed,
            },
            "results": self.results,
        }
        log_results(log_data, self.args.log_file)
        print(f"\nresult has saved to {self.args.log_file}")

        print("| cache size | cache hit rate | generate time |")
        print("|------------|-----------|------------|")

        for res in self.results:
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


# how to run:
# python -m sglang.launch_server --model-path /home/hdd/model/Meta-Llama-3-8B-Instruct
# python prefix_profiler.py
