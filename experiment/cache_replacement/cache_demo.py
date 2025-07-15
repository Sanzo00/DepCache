import argparse
import asyncio
import json
import os
import random
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from filelock import FileLock
from radix_cache import RadixCache, RadixCacheWithRid, TreeNode
from tqdm import tqdm
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

from depattn.dep_prompt import DepPrompt
from utils.base import print_text

random.seed(2000)
from third_party.sglang.python.sglang.srt.configs.model_config import ModelConfig
from third_party.sglang.python.sglang.srt.managers.schedule_batch import (
    Req,
    ScheduleBatch,
    global_server_args_dict,
)
from third_party.sglang.python.sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
)
from third_party.sglang.python.sglang.srt.sampling.sampling_params import SamplingParams
from utils.prompt import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)

global_server_args_dict["attention_backend"] = "torch_native"

import uuid

from third_party.sglang.python.sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    ReqToTokenPool,
    TokenToKVPoolAllocator,
)
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    get_date_now,
    read_json,
    save_to_json,
)
from utils.prompt import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)

# torch.cuda.set_device(2)

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"


data_path = {
    "multihop_llama3": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json",
    "multihop_mistral": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_mistral.json",
    "multihop_qwen": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json",
    "rgb_llama3": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json",
    "rgb_mistral": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_mistral.json",
    "rgb_qwen": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json",
    "rgb_llama3_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_llama3.json",
    "rgb_mistral_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_mistral.json",
    "rgb_qwen_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_qwen.json",
    "multihop_llama3_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_llama3.json",
    "multihop_mistral_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_mistral.json",
    "multihop_qwen_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_qwen.json",
    "rgb_path300_num200": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num200.json",
    "rgb_path300_num50": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num50.json",
    "rgb_path200_num50": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path200_num50.json",
    "rgb_path250_num500": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path250_num500.json",
    "rgb_path300_num500": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num500.json",
    "rgb_path300_num1000": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num1000.json",
    "rgb_path250_num200": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path250_num200.json",
}


def calculate_cache_hit(
    datas,
    # log_file,
    tokenizer,
    ent,
):

    data = []
    cache_hit_rate = []
    tree = RadixCache(
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        disable=False,
    )
    for i, item in enumerate(tqdm(datas, total=len(datas))):

        context = item["context"] if ent == -1 else item["context"][:ent]

        id_q = item["id"]
        path_token_list = []
        all_hit_token_num = 0
        all_token_num = 0

        for subgraph in context:
            for path in subgraph:
                path_token = tokenizer.encode(path, add_special_tokens=False)

                value, _ = tree.match_prefix(path_token)

                all_hit_token_num += len(value)
                all_token_num += len(path_token)
                path_token_list.append(path_token)

        for token in path_token_list:
            tree.insert(key=token, value=torch.tensor(token, dtype=torch.int64))

        cache_hit_rate.append(all_hit_token_num / all_token_num)
        # print_text(f"id_question: {id_q}\n", color="blue")
        # print_text(f"cache_hit_rate: {all_hit_token_num/all_token_num}\n", color="blue")

        # item_new = {
        #     "id": id_q,
        #     "cache_hit_rate": all_hit_token_num / all_token_num,
        # }
        # data.append(item_new)
        # save_to_json(file_path=log_file, data=data)

    avg_cache_hit_rate = np.average(cache_hit_rate)
    print_text(f"avg_cache_hit_rate: {avg_cache_hit_rate}\n", color="blue")
    # data.append(
    #     {
    #         "avg_cache_hit_rate": avg_cache_hit_rate,
    #     }
    # )
    # save_to_json(file_path=log_file, data=data)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Script to benchmark attention algorithm implementations."
    )

    parser.add_argument(
        "--num",
        type=int,
        default=-1,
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
        "--distribution",
        type=str,
        default="poisson",
        choices=["poisson", "uniform", "hawkes", "nopoisson"],
        help="Distribution type for request intervals (poisson or uniform)",
    )
    parser.add_argument(
        "--req-rate",
        type=float,
        default=10.0,
        help="Average number of requests per second",
    )
    parser.add_argument(
        "--scheduler-policy",
        type=str,
        default="fcfs",
        choices=["fcfs", "lpm", "lsp"],
        help="Scheduling policy: 'fcfs' (First Come First Serve), 'lpm' (Longest Prefix Match), 'lsp' (Longest Shared Prefix)",
    )
    parser.add_argument(
        "--scheduler-size",
        type=int,
        default=32,
        help="scheduler window size",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="/home/hdd/model/Meta-Llama-3-8B-Instruct",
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
        default=4,
        help="kv cache memory size",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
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
    return parser.parse_args()


def load_dataset(dataname):
    data_file = data_path[dataname]
    return read_json(file_path=data_file)


def exp_cache_hit(tokenizer):
    for dataset in ["multihop_llama3", "rgb_llama3"]:
        data_file = data_path[dataset]
        data = read_json(file_path=data_file)
        num = min(args.num, len(data)) if args.num > 0 else len(data)

        calculate_cache_hit(
            data[:num],
            # log_file,
            tokenizer,
            args.ent,
        )


class ReadyQueue:

    def __init__(self, tokenizer):
        self.lock = threading.Lock()
        self.requests = []
        self.tokenizer = tokenizer

    def generate_req(self, item):
        dep_prompt = DepPrompt(
            self.tokenizer,
            system=llama_preamble,
            context=item["context"],
            query=llama_query.format(question=item["question"]),
            id=item["id"],
        )
        req = Req(
            rid=uuid.uuid4().hex,
            origin_input_text=None,
            origin_input_ids=dep_prompt.origin_input_ids,
            sampling_params=SamplingParams(stop=[]),
        )
        req.dep_prompt = dep_prompt

        return req

    def append(self, item):
        """Append a single item to the end of the queue."""
        with self.lock:
            req = self.generate_req(item)
            self.requests.append(req)

    def get_all(self):
        """Retrieve and clear all items from the queue (thread-safe)."""
        with self.lock:
            ret = list(self.requests)  # make a copy to avoid reference issues
            self.requests.clear()
            return ret

    def prepend(self, item):
        """Insert one or multiple items to the front of the queue."""
        with self.lock:
            if not isinstance(item, list):
                item = [item]
            self.requests = item + self.requests

    def size(self):
        """Return the number of items currently in the queue."""
        with self.lock:
            return len(self.requests)


class CacheDemo:

    def __init__(self, args):
        self.output_file = args.output_file
        self.log_file = args.log_file

        self.dataset_name = args.dataset
        self.model_name = args.model

        # server info
        self.cache_policy = args.cache_policy
        self.kv_mem_size = args.kv_mem_size
        self.batch_size = args.batch_size

        # config for request distribution
        self.distribution = args.distribution
        self.req_num = args.req_num
        self.req_rate = args.req_rate
        self.req_dist = args.req_dist
        self.temp_window = args.temp_window
        self.temp_ratio = args.temp_ratio
        self.zipf_alpha = args.zipf_alpha
        self.window_size = args.window_size
        self.hist_weight = args.hist_weight
        self.future_weight = args.future_weight
        self.scheduler_policy = args.scheduler_policy
        self.scheduler_size = args.scheduler_size

        TreeNode.set_cache_policy(self.cache_policy)
        TreeNode.update_hist_future_weight(self.hist_weight, self.future_weight)

        # file lock
        self.loglock = FileLock("log.lock")
        self.simpleloglock = FileLock("log_simple.lock")
        self.resultlock = FileLock("result.lock")

        torch.cuda.set_device(args.device)

        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.model_name,
            use_fast=False,
        )

        self.ready_queue = ReadyQueue(tokenizer=self.tokenizer)

        # Load the dataset
        self.dataset = load_dataset(self.dataset_name)

        if self.req_dist != "original":
            self.dataset = self.generate_req_dist(self.dataset)
        else:
            self.req_num = len(self.dataset)

        self.req_id = [item["id"] for item in self.dataset]

        print(f"{self.req_id=}")

        # self.response_queue = queue.Queue()
        self.pbar = tqdm(total=len(self.dataset))

        self.performance_metrics = {
            "ttft": [],
            "latency": [],
            "prompt_tokens": [],
            "cached_tokens": [],
            "cache_hit_rate": [],
            "req_queue": [],
            "running_req": [],
        }

        self.req_to_token_pool = ReqToTokenPool(
            size=self.batch_size + 1,
            max_context_len=20000,
            device="cpu",
            enable_memory_saver=False,
        )

        self.head_dim = 128
        self.head_num = 32
        self.layer_num = 32
        self.cell_size = (
            self.head_dim * self.head_num * self.layer_num * 2 / 2
        )  # llama 131072
        self.max_total_num_tokens = int(self.kv_mem_size * 1024**3 // self.cell_size)

        self.max_prefill_tokens = 16384
        self.chunked_prefill_size = 20000

        self.kv_cache_dtype = torch.float16

        self.token_to_kv_pool = MHATokenToKVPool(
            self.max_total_num_tokens,
            page_size=1,
            dtype=self.kv_cache_dtype,
            head_num=self.head_num,
            head_dim=self.head_dim,
            layer_num=self.layer_num,
            device="cpu",
            enable_memory_saver=False,
        )

        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            self.max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            device="cpu",
            kvcache=self.token_to_kv_pool,
        )

        self.tree_cache = RadixCache(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            page_size=1,
            disable=False,
        )

        self.tree_cache.cachedemo = self

    def print_args(self):
        print("===== CacheDemon Parameter =====")
        print(f"{self.dataset_name=}")
        print(f"{self.cache_policy=}")
        print(f"{self.batch_size=}")
        print(f"{self.req_num=}")
        print(f"{self.req_rate=}")
        print(f"{self.req_dist=}")
        print(f"{self.temp_window=}")
        print(f"{self.temp_ratio=}")
        print(f"{self.zipf_alpha=}")
        print(f"{self.window_size=}")
        print(f"{self.hist_weight=}")
        print(f"{self.future_weight=}")
        print(f"{self.distribution=}")
        print("================================")

    def get_system_context_input_ids(self, req: Req):
        dep_prompt = req.dep_prompt
        system_subgraph_input_ids = [dep_prompt.system.input_ids]
        prompt_order = dep_prompt.prompt_order
        for node_id in prompt_order[1:-1]:
            system_subgraph_input_ids += dep_prompt.id2node[node_id].origin_input_ids
        return system_subgraph_input_ids

    def compute_one_batch(self, reqs):

        slap = len(reqs) * random.uniform(0.15, 0.2)
        time.sleep(slap)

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

    def request_sender(self):
        async def request_loop():
            idx = 0
            while True:
                sleep_time = random.expovariate(self.req_rate)
                await asyncio.sleep(sleep_time)
                self.ready_queue.append(self.dataset[idx])
                idx += 1
                if idx >= len(self.dataset):
                    break

        # Create and run the event loop for asynchronous requests
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(request_loop())
        loop.close()

    def depcache_cache_info(self, req_x: Req, all_input_ids: List[List[int]]):
        # step2. compute the prefix indices of each input_ids
        prefix_indices_list = []
        all_last_nodes = []
        cache_hit_length = []
        cache_unhit_length = []
        token_length = []
        for input_ids in all_input_ids:
            prefix_indices, last_node = self.tree_cache.match_prefix(input_ids)

            if len(prefix_indices) > 0:
                prefix_indices_list.append(prefix_indices)
                all_last_nodes.append(last_node)
            cache_hit_length.append(len(prefix_indices))
            cache_unhit_length.append(len(input_ids) - len(prefix_indices))
            token_length.append(len(input_ids))

        if len(prefix_indices_list) > 0:
            prefix_indices_tensor = torch.cat(prefix_indices_list, dim=0)
        else:
            prefix_indices_tensor = []

        # print(f"{len(prefix_indices_tensor)=}, {len(req_x.origin_input_ids)=}")
        req_x.prefix_indices = prefix_indices_tensor
        req_x.last_node = all_last_nodes

        # print(f"depcache cache info {req_x.rid} ids: {[x.id for x in req_x.last_node]}")
        # step3. compute the cache_hit and cache_unhit info for prepare the attention mask
        req_x.cache_hit_offset = np.cumsum([0] + cache_hit_length)
        req_x.cache_unhit_offset = np.cumsum([0] + cache_unhit_length)
        req_x.token_length_offset = np.cumsum([0] + token_length)
        req_x.cache_unhit_num = req_x.cache_unhit_offset[-1]
        req_x.cache_hit_num = req_x.cache_hit_offset[-1]
        req_x.cache_unhit_offset += (
            req_x.cache_hit_num  # the unhit input_ids is place after the hit kv cache
        )

    def compute_prefix_len(self, req):

        system_subgraph_input_ids = self.get_system_context_input_ids(req)

        prefix_len = 0
        for input_ids in system_subgraph_input_ids:

            prefix_indices, _ = self.tree_cache.match_prefix(input_ids)

            prefix_len += len(prefix_indices)

        return prefix_len

    def show_first_reqs(self, reqs, num=5, info=""):
        print("all req num:", len(reqs), info)
        for req in reqs[:num]:
            # print(type(req), req.rid)
            # print(req)
            print(req.rid, self.compute_prefix_len(req))

    def longest_prefix_match(self, reqs):

        pre_reqs = reqs[: self.scheduler_size]
        last_reqs = reqs[self.scheduler_size :]

        self.show_first_reqs(reqs, info="(reqs) before sort by longest prefix match")
        self.show_first_reqs(
            pre_reqs, info="(pre_reqs) before sort by longest prefix match"
        )

        pre_reqs.sort(key=lambda r: (-self.compute_prefix_len(r)))
        reqs = pre_reqs + last_reqs
        self.show_first_reqs(reqs, info="(reqs) after sort by longest prefix match")
        self.show_first_reqs(
            pre_reqs, info="(pre_reqs) after sort by longest prefix match"
        )

        # for req in reqs[:5]:
        #     print(req.rid, self.compute_prefix_len(req))

        return reqs

    def longest_shared_prefix(self, reqs):
        pre_reqs = reqs[: self.scheduler_size]
        last_reqs = reqs[self.scheduler_size :]

        self.show_first_reqs(reqs, info="before longest_shared_prefix")

        tree_cache = RadixCacheWithRid(page_size=1)

        # 1. insert req.prefix into cache
        all_prefix_len = 0
        for req in pre_reqs:
            system_subgraph_input_ids = self.get_system_context_input_ids(req)
            for input_ids in system_subgraph_input_ids[1:]:
                prefix_ids, _ = self.tree_cache.match_prefix(input_ids)
                all_prefix_len += len(prefix_ids)
                if len(prefix_ids) <= 10:
                    continue
                tree_cache.insert(req, prefix_ids.tolist(), prefix_ids)

                # print(f"match input_ids, {input_ids=}")
                check_prefix_ids, _ = tree_cache.match_prefix(prefix_ids.tolist())
                # print(f"{check_prefix_ids=}, {prefix_ids=}")
                assert len(check_prefix_ids) == len(prefix_ids)

        print("all_prefix_len:", all_prefix_len)
        if all_prefix_len == 0:
            return reqs

        # 2. traverse the cache_tree to get longest_shard reqs

        shared_batches = tree_cache.find_largest_shared_prefixes(
            tree_cache.root_node, []
        )

        print(f"{len(shared_batches)=}")
        if len(shared_batches) == 0:
            return reqs

        print("before sort")
        for x in shared_batches[:5]:
            print(x[0], [y.rid for y in x[1][:5]])
        shared_batches.sort(key=lambda x: (-x[0], -len(x[1])))  # 优先长前缀，其次请求多
        print("after sort")
        for x in shared_batches[:5]:
            print(x[0], [y.rid for y in x[1][:5]])

        print(f"{len(shared_batches)=}")

        if all_prefix_len > 0 and not shared_batches:
            print("traver tree_cache is fucked!")
            assert False

        if shared_batches:
            req_st = set()
            new_reqs = []
            for batch in shared_batches:
                for req in batch[1]:
                    if req in req_st:
                        continue
                    req_st.add(req)
                    new_reqs.append(req)

            not_match_reqs = [x for x in pre_reqs if x not in req_st]
            new_reqs += not_match_reqs
            new_reqs += last_reqs
        else:
            new_reqs = reqs

        assert len(new_reqs) == len(reqs)

        self.show_first_reqs(new_reqs, info="after longest_shared_prefix")
        return new_reqs

    def test_longest_prefix_shared(self):
        req = Req

    def process_reqs(self, reqs):

        adder = PrefillAdder(
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            None,
            0.7,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
            0,
        )

        num = 0
        run_reqs = []
        for req in reqs[: self.batch_size]:

            system_subgraph_input_ids = self.get_system_context_input_ids(req)

            self.depcache_cache_info(req, system_subgraph_input_ids)
            req.init_next_round_input()

            res = adder.add_one_req(req, False)

            if res != AddReqResult.CONTINUE:
                break

            run_reqs.append(req)
            num += 1

        return run_reqs, reqs[num:]

    def just_store(self, batch):
        for id, req in enumerate(batch.reqs):
            req.output_ids.append(200)
            req.finished_reason = True
            self.tree_cache.cache_finished_req(req)

    def check_memory(self):
        available_size = (
            self.token_to_kv_pool_allocator.available_size()
            + self.tree_cache.evictable_size()
        )
        protected_size = self.tree_cache.protected_size()
        memory_leak = available_size != (self.max_total_num_tokens)
        if memory_leak:
            # evictable_size = self.tree_cache.evictable_size()
            # , {evictable_size=}
            msg = (
                "KV cache pool leak detected! "
                f"{available_size=}, {protected_size=}, {self.max_total_num_tokens=}\n"
                f"{self.token_to_kv_pool_allocator.available_size()=}\n"
                f"{self.tree_cache.evictable_size()=}\n"
            )
            print(msg)

    def request_handler(self):

        while True:
            reqs = self.ready_queue.get_all()
            if len(reqs) == 0:
                continue

            print("request_handler len(reqs)", len(reqs))
            # for req in reqs:
            #     print(type(req))

            if self.scheduler_policy == "lpm":
                reqs = self.longest_prefix_match(reqs)
            elif self.scheduler_policy == "lsp":
                reqs = self.longest_shared_prefix(reqs)

            run_reqs, last_reqs = self.process_reqs(reqs)
            self.ready_queue.prepend(last_reqs)
            assert len(run_reqs) > 0

            print(f"running {len(run_reqs)} reqs")

            # Create a new batch
            new_batch = ScheduleBatch.init_new(
                run_reqs,
                self.req_to_token_pool,
                self.token_to_kv_pool_allocator,
                self.tree_cache,
                # ModelConfig(),
                None,
                False,
                None,
                None,
                None,
            )

            # print('start prepare_for_extend')
            new_batch.prepare_for_extend()

            # print('start compute_one_batch')
            self.compute_one_batch(run_reqs)

            self.just_store(new_batch)

            self.check_memory()

            for req in run_reqs:
                prompt_num = len(req.fill_ids)
                cache_num = len(req.prefix_indices)
                cache_hit_rate = cache_num / prompt_num
                self.performance_metrics["prompt_tokens"].append(prompt_num)
                self.performance_metrics["cached_tokens"].append(cache_num)
                self.performance_metrics["cache_hit_rate"].append(cache_hit_rate)
                self.performance_metrics["req_queue"].append(self.ready_queue.size())
                self.performance_metrics["running_req"].append(len(run_reqs))

            self.print_metrics()

            self.pbar.update(len(run_reqs))

            if self.pbar.n == self.pbar.total:
                break

    def run(self):
        request_thread = threading.Thread(target=self.request_sender, daemon=True)
        response_thread = threading.Thread(target=self.request_handler, daemon=True)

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
            f"req_num:{self.req_num}, req_dist: {self.req_dist}, distribution: {self.distribution}, scheduler_policy: {self.scheduler_policy}, scheduler_size: {self.scheduler_size}, req_rate: {self.req_rate}, zipf_alpha: {self.zipf_alpha}, window_size: {self.window_size}"
        )
        print(
            f"temp_window: {self.temp_window}, temp_ratio: {self.temp_ratio}, hist_weight: {self.hist_weight}, future_weight: {self.future_weight}"
        )

        print(f"avg req_queue: {np.mean(self.performance_metrics['req_queue'])}")
        print(f"avg running reqs: {np.mean(self.performance_metrics['running_req'])}")

        print(f"KV memory size: {self.kv_mem_size}")
        print(f"Cache Policy: {self.cache_policy}")
        print(
            f"Average cache hit rate: {np.mean(self.performance_metrics['cache_hit_rate'])}"
        )

    def save_metrics(self, output_file):
        """Save metrics to JSON file"""

        cache_hit_rate = float(np.mean(self.performance_metrics["cache_hit_rate"]))

        metrics_data = {
            "dataset": self.dataset_name,
            "cache_policy": self.cache_policy,
            # "output_length": self.output_length,
            "kv_mem_size": self.kv_mem_size,
            "req_num": self.req_num,
            "req_rate": self.req_rate,
            "req_dist": self.req_dist,
            "scheduler_policy": self.scheduler_policy,
            "scheduler_size": self.scheduler_size,
            "distribution": self.distribution,
            "zipf_alpha": self.zipf_alpha,
            "temp_ratio": self.temp_ratio,
            "temp_window": self.temp_window,
            "window_size": self.window_size,
            "batch_size": self.batch_size,
            "cache_hit_rate": cache_hit_rate,
        }

        with self.resultlock:
            with open(output_file, "a") as f:
                f.write(json.dumps(metrics_data) + "\n")
        print(f"\nResults saved to {output_file}")

    def log_metrics_to_file(self, log_file):
        avg_cache_hit_rate = np.mean(self.performance_metrics["cache_hit_rate"])

        log_entry = f"{self.req_dist}, {self.distribution}, {self.cache_policy}, {self.scheduler_policy}, {self.scheduler_size}, {avg_cache_hit_rate:.4f}, {self.req_num} reqs, {self.req_rate} req/s,  {self.kv_mem_size}G, window_size: {self.window_size}, bs {self.batch_size}, avg_queue {np.round(np.mean(self.performance_metrics['req_queue']), 2)}, avg_runing {np.round(np.mean(self.performance_metrics['running_req']), 1)}\n"

        # Append to log file
        with self.loglock:
            with open(log_file, "a") as f:
                f.write(log_entry)
        print(f"Results appended to {log_file}")


if __name__ == "__main__":

    args = parse_args()
    print(args)

    CacheDemo(args).run()

    # ["rgb_llama3", "multihop_llama3", "rgb_path250_num200", "multihop_llama3_sim"]
    # datasets = ["rgb_path300_num500"]
    # device = 2
    # kv_mem_sizes = [16]  # [2,4,8,16]
    # rates = [8]
    # cache_policys = [
    #     "lru",
    #     "lru_future",
    #     "lfu",
    #     "lfu_future",
    #     "pgdsf",
    #     "pgdsf_future",
    # ]
    # ent = -1
    # batch_size = 8
    # window_sizes = [16]
    # req_dists = ["uniform"]  # ['uniform', 'zipf', 'temporal']
    # # req_nums=[300, 400, 500]
    # req_nums = [1000]  # [500, 1000]
    # zipf_alpha = 1.2
    # temp_ratio = 0.6
    # temp_windows = [50]  # [50, 100, 200]
    # hist_weight = 0.2
    # future_weight = 0.8

    # distributions = ["poisson"]
    # # distributions = ["poisson", "hawkes", "nopoisson"]
    # for dataset in datasets:
    #     for kv_mem_size in kv_mem_sizes:
    #         for rate in rates:
    #             for req_num in req_nums:
    #                 for req_dist in req_dists:
    #                     for cache_policy in cache_policys:
    #                         for ws in window_sizes:
    #                             for temp_w in temp_windows:
    #                                 for distribution in distributions:
    #                                     args.log_file = (
    #                                         f"./log/{dataset}_mem{kv_mem_size}.log"
    #                                     )

    #                                     args.output_file = (
    #                                         f"./log/{dataset}_mem{kv_mem_size}.log"
    #                                     )
    #                                     args.cache_policy = cache_policy
    #                                     args.kv_mem_size = kv_mem_size
    #                                     args.req_num = req_num
    #                                     args.req_rate = rate
    #                                     args.dataset = dataset
    #                                     args.req_dist = req_dist
    #                                     args.hist_weight = hist_weight
    #                                     args.future_weight = future_weight
    #                                     args.window_size = ws
    #                                     args.temp_window = temp_w
    #                                     args.temp_ratio = temp_ratio
    #                                     args.batch_size = batch_size
    #                                     args.distribution = distribution

    #                                     CacheDemo(args).run()
