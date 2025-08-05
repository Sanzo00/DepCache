from __future__ import annotations

"""
Copyright 2023-2024 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
The radix tree data structure for managing the KV cache.
"""

import heapq
import json
import os
import time
from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from third_party.sglang.python.sglang.srt.managers.schedule_batch import (
    ReqStatus,
    global_server_args_dict,
)
from third_party.sglang.python.sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
)
from third_party.sglang.python.sglang.srt.mem_cache.memory_pool import (
    ReqToTokenPool,
    TokenToKVPoolAllocator,
)

# from sglang.srt.managers.scheduler import Scheduler


if TYPE_CHECKING:
    from third_party.sglang.python.sglang.srt.managers.schedule_batch import Req


class TreeNode:

    counter = 0
    cache_policy = "lru"
    gdsf_time = 0
    hist_weight = 0.5
    future_weight = 0.5

    def __init__(self, id: Optional[int] = None):
        self.children = defaultdict(TreeNode)
        self.parent = None
        self.key = None
        self.value = None
        self.lock_ref = 0
        self.last_access_time = time.time()

        self.hit_count = 0

        # cache info
        self.frequency = 0
        self.total_cost = 0
        self.num_computed = 0
        self.avg_cost = 0
        # self.future_frequency = 0
        # self.future_access_time = 0

        self.gdsf_priority = 0  # for pgdsf and pgdsf_future
        self.lru_priority = 0  # for lru future
        self.lfu_priority = 0  # for lfu future
        self.reqs: List[Req] = []
        # self.pgdsf_future_priority = 0

        # indicating the node is loading KV cache from host
        self.loading = False
        # store the host indices of KV cache
        self.host_value = None

        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

    @property
    def evicted(self):
        return self.value is None

    @property
    def backuped(self):
        return self.host_value is not None

    def __lt__(self, other: "TreeNode"):
        return self._lt_lru(other)

    def _lt_lru(self, other):
        return self.last_access_time < other.last_access_time

    def _lt_lfu(self, other):
        return self.frequency < other.frequency

    def _lt_pgdsf(self, other):
        return self.gdsf_priority < other.gdsf_priority

    def _lt_lru_future(self, other):
        return self.lru_priority < other.lru_priority

    def _lt_lfu_future(self, other):
        return self.lfu_priority < other.lfu_priority

    def _lt_pgdsf_future(self, other):
        return self.gdsf_priority < other.gdsf_priority

    @classmethod
    def update_gdsf_time(cls, gdsf_time):
        TreeNode.gdsf_time = gdsf_time

    @classmethod
    def is_gdsf(cls):
        return "gdsf" in cls.cache_policy

    @classmethod
    def is_future(cls):
        return "future" in cls.cache_policy

    @classmethod
    def update_hist_future_weight(cls, hist_weight, future_weight):
        TreeNode.hist_weight = hist_weight
        TreeNode.future_weight = future_weight
        print(
            f"update_hist_future_weight: {TreeNode.hist_weight=} {TreeNode.future_weight=}"
        )

    @classmethod
    def set_cache_policy(cls, policy):
        assert policy in [
            "lru",
            "lfu",
            "pgdsf",
            "lru_future",  # lru + future info
            "lfu_future",  # lfu + future info
            "pgdsf_future",  # pgdsf + future info
            # "sgdsf", # pgdsf + future info
        ]

        cls.cache_policy = policy

        print(f"set cache plicy to {cls.cache_policy=}")

        if policy == "lru":
            cls.__lt__ = cls._lt_lru
        elif policy == "lfu":
            cls.__lt__ = cls._lt_lfu
        elif policy == "pgdsf":
            cls.__lt__ = cls._lt_pgdsf
        elif policy == "lru_future":
            cls.__lt__ = cls._lt_lru_future
        elif policy == "lfu_future":
            cls.__lt__ = cls._lt_lfu_future
        elif policy == "pgdsf_future":
            cls.__lt__ = cls._lt_pgdsf_future
        else:
            raise NotImplementedError


def _key_match_page_size1(key0: List, key1: List):
    i = 0
    for k0, k1 in zip(key0, key1):
        if k0 != k1:
            break
        i += 1
    return i


def _key_match_paged(key0: List, key1: List, page_size: int):
    min_len = min(len(key0), len(key1))

    i = 0
    while i < min_len:
        if key0[i : i + page_size] != key1[i : i + page_size]:
            break
        i += page_size

    return i


class RadixCacheWithRid(BasePrefixCache):
    def __init__(
        self,
        page_size: int,
        disable: bool = False,
        future_window_size=10,
    ):
        self.page_size = page_size
        self.disable = disable

        self.device = torch.device("cpu")

        self.window_size = future_window_size

        # for update node frequency (sgdsf cache algo)
        self.cachedemo = None

        if self.page_size == 1:
            self.key_match_fn = _key_match_page_size1
            self.get_child_key_fn = lambda key: key[0]
        else:
            self.key_match_fn = partial(_key_match_paged, page_size=page_size)
            self.get_child_key_fn = lambda key: tuple(key[:page_size])
        self.reset()

    def reset(self):
        self.root_node = TreeNode()
        self.root_node.key = []
        self.root_node.value = []
        self.root_node.lock_ref = 1
        self.evictable_size_ = 0
        self.protected_size_ = 0

    def match_prefix(self, key: List[int], **kwargs) -> Tuple[torch.Tensor, int]:
        """Find the matching prefix from the radix tree.
        Args:
            key: A list of token IDs to find a matching prefix.
        Returns:
            A tuple of a tensor of matching prefix token IDs and
            the last node that contains the prefix values. Note that
            this API can modify the internal state of the Radix tree.
            The last node create a new child if the prefix is shorter
            than the last node's value.
        """
        if self.disable or len(key) == 0:
            return (
                torch.empty(
                    (0,),
                    dtype=torch.int32,
                    device=self.device,
                ),
                self.root_node,
            )

        if self.page_size != 1:
            page_aligned_len = len(key) // self.page_size * self.page_size
            key = key[:page_aligned_len]

        value, last_node = self._match_prefix_helper(self.root_node, key, **kwargs)
        if value:
            value = torch.concat(value)
        else:
            value = torch.empty((0,), dtype=torch.int32, device=self.device)
        return value, last_node

    def insert(self, req: Req, key: List, value=None):
        if self.disable:
            return 0

        if value is None:
            value = [x for x in key]
        return self._insert_helper(req, self.root_node, key, value)

    def pretty_print(self):
        self._print_helper(self.root_node, 0)
        print(f"#tokens: {self.total_size()}")

    def total_size(self):
        return self._total_size_helper()

    def get_parent_nodes(self, node: TreeNode):
        parent_nodes = []
        curr_node = node
        while curr_node != self.root_node:
            parent_nodes.append(curr_node)
            curr_node = curr_node.parent
        return parent_nodes

    def get_all_nodes(self):
        node_stack = [self.root_node]
        all_nodes = []
        all_last_access_time = []
        all_frequency = []
        while len(node_stack):
            curr_node = node_stack.pop()
            if curr_node != self.root_node:
                all_nodes.append(curr_node)
                all_last_access_time.append(curr_node.last_access_time)
                all_frequency.append(curr_node.frequency)
            node_stack.extend(curr_node.children.values())
        return all_nodes, all_last_access_time, all_frequency

    def normalize(self, x, min_value, max_value):
        return (
            1 if min_value == max_value else (x - min_value) / (max_value - min_value)
        )

    ##### Internal Helper Functions #####
    def _match_prefix_helper(self, node: TreeNode, key: List, **kwargs):
        # update_future = kwargs.get("update_future", False)
        # freq = kwargs.get("freq", None)
        # update_time = kwargs.get("update_time", None)
        just_look = kwargs.get("just_look", None)
        if not just_look:
            node.frequency += 1  # lfu
            node.last_access_time = time.time()  # lru
            # print(f"{node.frequency=} {node.id=}")
            # assert False, f"{node.frequency=}"

        child_key = self.get_child_key_fn(key)

        # print(f"match {key=}, {len(key)=}")
        # print(f"match {child_key=} {node.children.keys()=}")
        # print(child_key in node.children.keys())

        value = []

        while len(key) > 0 and child_key in node.children.keys():
            child: TreeNode = node.children[child_key]
            if not just_look:
                child.last_access_time = time.time()  # lru
                child.frequency += 1  # lfu
                # print(f"{child.frequency=} {child.id=}")

            prefix_len = self.key_match_fn(child.key, key)
            # print(f"{prefix_len=}, {len(child.key)=}")
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                if TreeNode.is_gdsf() and not just_look:  # pgdsf
                    self.update_gdsf_priority(new_node)
                value.append(new_node.value)
                node = new_node
                break
            else:
                # print(f"{prefix_len=}, {child.value=}")
                value.append(child.value)
                # print(f"match {child.value=}")

                if TreeNode.is_gdsf() and not just_look:  # pgdsf
                    self.update_gdsf_priority(child)
                node = child
                key = key[prefix_len:]

                if len(key):
                    child_key = self.get_child_key_fn(key)

        return value, node

    def _split_node(self, key, child: TreeNode, split_len: int):
        # new_node -> child
        new_node = TreeNode()
        new_node.children = {self.get_child_key_fn(key[split_len:]): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len]
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:]
        new_node.parent.children[self.get_child_key_fn(key)] = new_node
        return new_node

    def find_largest_shared_prefixes(self, node: TreeNode, path):
        batches = []
        # print(type(node.key))
        # if node.key is not None and len(node.key) > 0:
        #     print(type(node.key[0]))

        childs = list(node.children.values())

        # print(f"{len(childs)=}")

        for child in childs:
            # print(f"{len(child.reqs)=}")
            # if len(child.reqs) < 2:
            #     continue
            curr_path = path + child.key
            # print(f"{len(curr_path)=}, {len(path)=}, {len(child.reqs)=}")
            batches.append((len(curr_path), list(node.reqs), curr_path))

        for child in childs:
            curr_path = path + child.key
            batches.extend(self.find_largest_shared_prefixes(child, curr_path))

        # current_path = path + node.key
        # if len(node.reqs) >= 2:
        #     batches.append((len(current_path), list(node.reqs), list(current_path)))

        # for child in node.children.values():
        #     batches.extend(self.find_largest_shared_prefixes(child, current_path))

        return batches

    def _insert_helper(self, req: Req, node: TreeNode, key: List, value):
        node.last_access_time = time.time()
        node.frequency += 1
        node.reqs.append(req)

        if len(key) == 0:
            return 0

        child_key = self.get_child_key_fn(key)

        total_prefix_length = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = time.time()
            prefix_len = self.key_match_fn(node.key, key)
            total_prefix_length += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]

            node.reqs.append(req)

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                node = new_node

                node.reqs.append(req)

            if len(key):
                child_key = self.get_child_key_fn(key)

        if len(key):
            # print(f"{child_key=}, {key=}")
            new_node = TreeNode()
            new_node.reqs.append(req)

            new_node
            new_node.parent = node
            new_node.key = key
            new_node.value = value
            node.children[child_key] = new_node
            self.evictable_size_ += len(value)

            # update node for cache miss node
            # self.update_cache_miss(new_node, len(key))
            if new_node.is_gdsf():
                new_node.gdsf_time = TreeNode.gdsf_time
                alpha = 0
                cur_node: TreeNode = new_node.parent
                while cur_node != self.root_node:
                    alpha += len(cur_node.key)
                    cur_node = cur_node.parent
                beta = len(key)
                self.update_gdsf_cache_miss(new_node, alpha, beta)

        return total_prefix_length

    def _print_helper(self, node: TreeNode, indent: int):
        """Prints the radix tree in a human-readable format."""
        stack = [(node, indent)]
        while stack:
            current_node, current_indent = stack.pop()
            print(
                " " * current_indent,
                len(current_node.key),
                current_node.key[:10],
                f"r={current_node.lock_ref}",
            )
            for key, child in current_node.children.items():
                stack.append((child, current_indent + 2))

                assert key == self.get_child_key_fn(
                    child.key
                ), f"{key=}, {self.get_child_key_fn(child.key)=}"

    def _delete_leaf(self, node):
        for k, v in node.parent.children.items():
            if v == node:
                break
        del node.parent.children[k]
        self.evictable_size_ -= len(node.key)

    def _total_size_helper(self):
        total_size = 0
        stack = [self.root_node]
        while stack:
            current_node = stack.pop()
            total_size += len(current_node.value)
            for child in current_node.children.values():
                if child.evicted:
                    continue
                stack.append(child)
        return total_size

    def _collect_leaves(self):
        ret_list = []
        stack = [self.root_node]

        while stack:
            cur_node = stack.pop()
            if len(cur_node.children) == 0:
                ret_list.append(cur_node)
            else:
                stack.extend(cur_node.children.values())

        return ret_list

    def cache_finished_req(self, *args, **kwargs):
        pass

    def cache_unfinished_req(self, *args, **kwargs):
        pass

    def dec_lock_ref(self, *args, **kwargs):
        pass

    def dec_lock_ref_nodes(self, *args, **kwargs):
        pass

    def evict(self, *args, **kwargs):
        pass

    def evictable_size(self, *args, **kwargs):
        return 0

    def inc_lock_ref(self, *args, **kwargs):
        pass

    def inc_lock_ref_nodes(self, *args, **kwargs):
        pass


class RadixCache(BasePrefixCache):
    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: TokenToKVPoolAllocator,
        page_size: int,
        disable: bool = False,
        future_window_size=10,
    ):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = page_size
        self.disable = disable

        self.window_size = future_window_size

        # for update node frequency (sgdsf cache algo)
        self.cachedemo = None

        if self.token_to_kv_pool_allocator:
            self.device = self.token_to_kv_pool_allocator.device
        else:
            self.device = torch.device("cpu")

        if self.page_size == 1:
            self.key_match_fn = _key_match_page_size1
            self.get_child_key_fn = lambda key: key[0]
        else:
            self.key_match_fn = partial(_key_match_paged, page_size=page_size)
            self.get_child_key_fn = lambda key: tuple(key[:page_size])
        self.reset()

        # todo: use relative path
        profile_file_path = "/home/hdd2/dataset/sglang_cache_metrics.jsonl"
        self.load_profile_data(profile_file_path)

    ##### Public API #####
    def load_profile_data(self, file_path):
        assert os.path.exists(file_path), f"{file_path}"

        profile_data = []
        with open(file_path, "r") as f:
            for line in f:
                profile_data.append(json.loads(line.strip()))

        profile_result = profile_data[0]["results"]

        self.profiler_info = {}

        for item in profile_result:
            alpha = item["reported_cached_tokens"]
            beta = item["reported_prompt_tokens"] - alpha
            generate_time = item["processing_time"]
            self.profiler_info[(alpha, beta)] = generate_time

        # print(f"{self.profiler_info=}")
        print(f"{len(self.profiler_info)=}")

        # print(f"{dict(list(self.profiler_info.items())[:100])=}")

    def reset(self):
        self.root_node = TreeNode()
        self.root_node.key = []
        self.root_node.value = []
        self.root_node.lock_ref = 1
        self.evictable_size_ = 0
        self.protected_size_ = 0

    def match_prefix(self, key: List[int], **kwargs) -> Tuple[torch.Tensor, int]:
        """Find the matching prefix from the radix tree.
        Args:
            key: A list of token IDs to find a matching prefix.
        Returns:
            A tuple of a tensor of matching prefix token IDs and
            the last node that contains the prefix values. Note that
            this API can modify the internal state of the Radix tree.
            The last node create a new child if the prefix is shorter
            than the last node's value.
        """
        if self.disable or len(key) == 0:
            return (
                torch.empty(
                    (0,),
                    dtype=torch.int32,
                    device=self.device,
                ),
                self.root_node,
            )

        if self.page_size != 1:
            page_aligned_len = len(key) // self.page_size * self.page_size
            key = key[:page_aligned_len]

        value, last_node = self._match_prefix_helper(self.root_node, key, **kwargs)
        if value:
            value = torch.concat(value)
        else:
            value = torch.empty((0,), dtype=torch.int32, device=self.device)
        return value, last_node

    def insert(self, key: List, value=None):
        if self.disable:
            return 0

        if value is None:
            value = [x for x in key]
        return self._insert_helper(self.root_node, key, value)

    def cache_depcache_req(self, req: Req, kv_indices: torch.tensor, finished: bool):
        # if unfinished request, insert path kv cache into tree_cache, and then update to token_to_kv_pool
        # if finished request, just insert path kv cache into tree_cache

        cache_hit_offset = req.cache_hit_offset
        cache_unhit_offset = req.cache_unhit_offset
        token_length_offset = req.token_length_offset
        input_ids = req.origin_input_ids
        # TODO(sanzo): chunked req will call cache_unfinished_req, maybe generate multiple small req for depcache reqs
        assert len(input_ids) >= token_length_offset[-1], print(
            f"increase the chunked_prefill_size to {token_length_offset[-1]}"
        )

        new_last_nodes_unfinied_req = []
        # new_prefix_indices = []
        # print(f"{req.rid=}")
        # print(f"{len(req.prefix_indices)=} {req.extend_input_len=}")
        # all_path_len = 0
        # all_new_prefix_len = 0
        # all_free_len = 0

        for idx in range(len(cache_hit_offset) - 1):
            unhit_start = cache_unhit_offset[idx]
            unhit_end = cache_unhit_offset[idx + 1]
            unhit_len = unhit_end - unhit_start

            hit_start = cache_hit_offset[idx]
            hit_end = cache_hit_offset[idx + 1]
            hit_len = hit_end - hit_start

            token_start = token_length_offset[idx]
            token_end = token_length_offset[idx + 1]
            token_len = token_end - token_start

            path_token_ids = input_ids[token_start:token_end]
            path_kv_indices = torch.cat(
                (kv_indices[hit_start:hit_end], kv_indices[unhit_start:unhit_end]),
                dim=0,
            )
            assert len(path_kv_indices) == len(
                path_token_ids
            ), f"{len(path_kv_indices)=} {len(path_token_ids)=}"

            # insert path kv cache
            # match_prefix, _ = self.match_prefix(path_token_ids)
            new_prefix_len = self.insert(path_token_ids, path_kv_indices.clone())
            # print(
            #     f"insert {len(path_token_ids)-new_prefix_len}, {len(path_token_ids)=} {new_prefix_len=}"
            # )

            # print(
            #     f"insert {hash(tuple(path_token_ids))} {len(path_token_ids)=}, {new_prefix_len=} {hit_len=} free{new_prefix_len - hit_len}"
            # )
            # all_free_len += new_prefix_len - hit_len

            # all_path_len += len(path_token_ids)
            # all_new_prefix_len += new_prefix_len

            # match_prefix_len = len(match_prefix)

            # assert (
            #     match_prefix_len == new_prefix_len
            # ), f"{match_prefix_len=} {new_prefix_len=}"

            assert new_prefix_len >= hit_len, f"{hit_len=} {new_prefix_len=}"

            # hit_kv_indices = kv_indices[hit_start:hit_end].tolist()
            # unhit_kv_indices = kv_indices[unhit_start:unhit_end].tolist()
            # print(f"path_token_ids: {path_token_ids[:5]}...{path_token_ids[-5:]} {len(path_token_ids)}")
            # print(f'path_kv_indices(hit): {hit_kv_indices[:5]}...{hit_kv_indices[-5:]} {len(hit_kv_indices)}')
            # print(f'path_kv_indices(unhit): {unhit_kv_indices[:5]}...{unhit_kv_indices[-5:]} {len(unhit_kv_indices)}')

            # free the kv cache which already store in the tree_cache
            # assert (
            #     token_len >= new_prefix_len >= hit_len
            # ), f"{token_len=} {new_prefix_len=} {hit_len=}"
            # todo: AssertionError: token_len=20 new_prefix_len=18 hit_len=20

            # if new_prefix_len > hit_len:
            #     self.token_to_kv_pool_allocator.free(
            #         kv_indices[unhit_start : unhit_start + new_prefix_len - hit_len]
            #     )
            # else:

            #     self.token_to_kv_pool_allocator.free(
            #         kv_indices[new_prefix_len : hit_end]
            #     )

            #     self.token_to_kv_pool_allocator.free(
            #         kv_indices[unhit_start : unhit_end]
            #     )

            # new_prefix_len = max(hit_len, new_prefix_len)
            self.token_to_kv_pool_allocator.free(
                kv_indices[unhit_start : unhit_start + new_prefix_len - hit_len]
            )

            if not finished:  # update the prefix_indices in token_to_kv_pool
                new_indices, new_last_node = self.match_prefix(
                    path_token_ids, just_look=True
                )
                assert len(new_indices) == len(path_token_ids) == token_len
                self.req_to_token_pool.write(
                    (req.req_pool_idx, slice(token_start, token_end)),
                    new_indices,
                )
                new_last_nodes_unfinied_req.append(new_last_node)
                # req.prefix_indices[token_start: token_end] = new_indices
                # new_prefix_indices.append(new_indices)

        # print(f"{all_path_len=} query {len(req.dep_prompt.query.input_ids)}")
        # print(f"{all_new_prefix_len=}")
        # print(f"{all_free_len=}")

        if not finished:
            self.dec_lock_ref_nodes(req.last_node)
            req.last_node = new_last_nodes_unfinied_req
            self.inc_lock_ref_nodes(req.last_node)

            assert req.first_req is not None

            # if (
            #     req.first_req is not None
            # ):  # dummy req (first_req is None) not need release mem slot
            # query_len = len(req.dep_prompt.query.input_ids)
            # new_prefix_len = token_length_offset[-1] + query_len
            # req.prefix_indices = self.req_to_token_pool.req_to_token[req.req_pool_idx][
            #     :new_prefix_len
            # ]
            # new_prefix_indices_tensor = torch.cat(new_prefix_indices, dim=0)
            # assert torch.equal(req.prefix_indices, new_prefix_indices_tensor)

        else:
            # print(f"req {req.rid} release memory.")
            self.req_to_token_pool.free(req.req_pool_idx)
            self.dec_lock_ref_nodes(req.last_node)

            # assert global_server_args_dict['disable_dummy_request']
            query_len = len(req.dep_prompt.query.input_ids)
            prefix_len = token_length_offset[-1]
            self.token_to_kv_pool_allocator.free(
                kv_indices[prefix_len : prefix_len + query_len]
            )

            req.last_node = []

    def cache_finished_req(self, req: Req):
        """Cache request when it finishes."""
        if self.disable:
            kv_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, : len(req.origin_input_ids) + len(req.output_ids) - 1
            ]
            self.token_to_kv_pool_allocator.free(kv_indices)
            self.req_to_token_pool.free(req.req_pool_idx)
            return

        token_ids = (req.origin_input_ids + req.output_ids)[:-1]
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(token_ids)
        ]

        # two case for dep req: 1) only prefill 2) prefill + decode
        # one case for normal req: prefill or prefill + decode
        self.cache_depcache_req(req, kv_indices, finished=True)

    def cache_unfinished_req(self, req: Req):
        """Cache request when it is unfinished."""
        if self.disable:
            return

        token_ids = req.fill_ids
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(token_ids)
        ]

        # tow type req: dep req and normal req, both do prefill + decode

        if req.status == ReqStatus.QUERY:  # for dep req
            self.cache_depcache_req(req, kv_indices, finished=False)
            req.already_cache_unfinish = True
        else:  # fro normal req

            if self.page_size != 1:
                page_aligned_len = len(kv_indices) // self.page_size * self.page_size
                page_aligned_kv_indices = kv_indices[:page_aligned_len].clone()
            else:
                page_aligned_len = len(kv_indices)
                page_aligned_kv_indices = kv_indices.clone()
            page_aligned_token_ids = token_ids[:page_aligned_len]

            # Radix Cache takes one ref in memory pool
            new_prefix_len = self.insert(
                page_aligned_token_ids, page_aligned_kv_indices
            )
            self.token_to_kv_pool_allocator.free(
                kv_indices[len(req.prefix_indices) : new_prefix_len]
            )

            # The prefix indices could be updated, reuse it
            new_indices, new_last_node = self.match_prefix(
                page_aligned_token_ids, just_look=True
            )
            assert len(new_indices) == len(page_aligned_token_ids)
            self.req_to_token_pool.write(
                (req.req_pool_idx, slice(len(req.prefix_indices), len(new_indices))),
                new_indices[len(req.prefix_indices) :],
            )

            self.dec_lock_ref_nodes(req.last_node)
            self.inc_lock_ref(new_last_node)

            # `req.prefix_indices` will be used in `PrefillAdder::add_chunked_req` later
            if self.page_size != 1:
                req.prefix_indices = torch.cat(
                    [new_indices, kv_indices[len(new_indices) :]]
                )
            else:
                req.prefix_indices = new_indices
            req.last_node = new_last_node

    def pretty_print(self):
        self._print_helper(self.root_node, 0)
        print(f"#tokens: {self.total_size()}")

    def total_size(self):
        return self._total_size_helper()

    def bilinear_cost(self, alpha, beta):

        alpha_values = sorted(set(a for a, _ in self.profiler_info.keys()))
        beta_values = sorted(set(b for _, b in self.profiler_info.keys()))

        # Find the closest lower and upper bounds for alpha and beta
        alpha_l = max([a for a in alpha_values if a <= alpha], default=None)
        alpha_h = min([a for a in alpha_values if a > alpha], default=None)
        beta_l = max([b for b in beta_values if b <= beta], default=None)
        beta_h = min([b for b in beta_values if b > beta], default=None)

        try:
            # return the nearest neighbor's value, If any missing
            if None in (alpha_l, alpha_h, beta_l, beta_h):
                closest = min(
                    self.profiler_info.keys(),
                    key=lambda k: (abs(k[0] - alpha), abs(k[1] - beta)),
                )
                return self.profiler_info[closest]

            T_alphaL_betaL = self.profiler_info.get((alpha_l, beta_l), 0)
            T_alphaH_betaL = self.profiler_info.get((alpha_h, beta_l), 0)
            T_alphaL_betaH = self.profiler_info.get((alpha_l, beta_h), 0)
            T_alphaH_betaH = self.profiler_info.get((alpha_h, beta_h), 0)

            T_l = T_alphaL_betaL + (alpha - alpha_l) / (alpha_h - alpha_l) * (
                T_alphaH_betaL - T_alphaL_betaL
            )
            T_h = T_alphaL_betaH + (alpha - alpha_l) / (alpha_h - alpha_l) * (
                T_alphaH_betaH - T_alphaL_betaH
            )

            T_alpha_beta = T_l + (beta - beta_l) / (beta_h - beta_l) * (T_h - T_l)
            # print(f"####bilinear_cost {alpha=} {beta=}; {alpha_l=} {alpha_h=} {beta_l=} {beta_h=} {T_alpha_beta=}")
            return T_alpha_beta

        except Exception as e:

            assert False

    def update_lru_priority(self, node: TreeNode, hist_priority, future_priority):
        node.lru_priority = (
            TreeNode.hist_weight * hist_priority
            + TreeNode.future_weight * future_priority
        )

    def update_lfu_priority(self, node: TreeNode, hist_priority, future_priority):
        node.lfu_priority = (
            TreeNode.hist_weight * hist_priority
            + TreeNode.future_weight * future_priority
        )

    def update_gdsf_priority(self, node: TreeNode, future_freq=0):
        node.gdsf_priority = TreeNode.gdsf_time + node.avg_cost * (
            node.frequency + future_freq
        )
        # node.pgdsf_future_priority = TreeNode.gdsf_time + node.avg_cost * node.frequency

    def update_gdsf_cache_miss(self, node: TreeNode, alpha: int, beta: int):
        T_alpha_beta = self.bilinear_cost(alpha, beta)
        node.total_cost += T_alpha_beta / beta
        node.num_computed += 1
        node.avg_cost = node.total_cost / node.num_computed
        node.gdsf_priority = TreeNode.gdsf_time + node.avg_cost * node.frequency

    def get_future_access_last_nodes(self):

        waiting_reqs = self.cachedemo.ready_queue.get_all()
        self.cachedemo.ready_queue.prepend(waiting_reqs)

        print(f"#### get {len(waiting_reqs)} future_req ")
        req_len = len(waiting_reqs)

        last_with_weight = []

        for idx, req in enumerate(waiting_reqs):
            # all_input_ids = self.scheduler.get_system_context_input_ids(req)
            all_input_ids = self.cachedemo.get_system_context_input_ids(req)
            for input_ids in all_input_ids[1:]:  # jumpy the system prompt
                # prefix_indices, _ = self.tree_cache.match_prefix(input_ids)
                # if len(prefix_indices) > 0:
                _, last_node = self.match_prefix(
                    key=input_ids,
                    just_look=True,
                )

                if last_node != self.root_node:
                    weight = req_len - idx
                    last_with_weight.append((last_node, weight))

        return last_with_weight

    def get_parent_nodes(self, node: TreeNode):
        parent_nodes = []
        curr_node = node
        while curr_node != self.root_node:
            parent_nodes.append(curr_node)
            curr_node = curr_node.parent
        return parent_nodes

    def get_all_nodes(self):
        node_stack = [self.root_node]
        all_nodes = []
        all_last_access_time = []
        all_frequency = []
        while len(node_stack):
            curr_node = node_stack.pop()
            if curr_node != self.root_node:
                all_nodes.append(curr_node)
                all_last_access_time.append(curr_node.last_access_time)
                all_frequency.append(curr_node.frequency)
            node_stack.extend(curr_node.children.values())
        return all_nodes, all_last_access_time, all_frequency

    def normalize(self, x, min_value, max_value):
        return (
            1 if min_value == max_value else (x - min_value) / (max_value - min_value)
        )

    # compute future priority for all nodes
    def compute_future_priority(
        self, last_nodes_with_weight: List[Tuple[TreeNode, int]]
    ):

        all_nodes, all_last_access_time, all_frequency = self.get_all_nodes()

        min_access_time = min(all_last_access_time)
        max_access_time = max(all_last_access_time)

        min_frequency = min(all_frequency)
        max_frequency = max(all_frequency)

        all_weight = [v[1] for v in last_nodes_with_weight]
        min_weight = min(all_weight) if len(all_weight) > 0 else None
        max_weight = max(all_weight) if len(all_weight) > 0 else None

        print(f"last_nodes_with_weight {len(last_nodes_with_weight)=}")
        print(f"all_nodes {len(all_nodes)=}")
        print(f"{min_access_time=} {max_access_time=}")
        print(f"{min_weight=} {max_weight=}")
        print(f"{min_frequency=} {max_frequency=}")
        print(f"cache_poilcy {TreeNode.cache_policy}")

        # init future priority for all nodes
        for node in all_nodes:

            if TreeNode.cache_policy == "pgdsf_future":
                self.update_gdsf_priority(node, 0)

            elif TreeNode.cache_policy == "lru_future":
                hist = self.normalize(
                    node.last_access_time, min_access_time, max_access_time
                )
                self.update_lru_priority(node, hist, 0)

            elif TreeNode.cache_policy == "lfu_future":
                hist = self.normalize(node.frequency, min_frequency, max_frequency)
                self.update_lfu_priority(node, hist, 0)

        # update future priority for future access nodes
        future_weight = {}
        for last_node, weight in last_nodes_with_weight:

            parent_nodes = self.get_parent_nodes(last_node)

            for node in parent_nodes:

                if node not in future_weight:
                    future_weight[node] = weight
                elif future_weight[node] >= weight:
                    continue

                if TreeNode.cache_policy == "pgdsf_future":
                    self.update_gdsf_priority(node, weight)

                elif TreeNode.cache_policy == "lru_future":
                    hist = self.normalize(
                        node.last_access_time, min_access_time, max_access_time
                    )
                    future = self.normalize(weight, min_weight, max_weight)
                    self.update_lru_priority(node, hist, future)

                elif TreeNode.cache_policy == "lfu_future":
                    hist = self.normalize(node.frequency, min_frequency, max_frequency)
                    future = self.normalize(weight, min_weight, max_weight)
                    self.update_lfu_priority(node, hist, future)
                else:
                    raise NotImplemented

        print(f"future_access_nodes {len(future_weight)}")

    def evict(self, num_tokens: int):
        if self.disable:
            return

        if TreeNode.is_future():
            # assert self.scheduler is not None

            # # clearn pre future priority
            # if self.pre_future_nodes_wight_weight:
            #     self.update_pgdsf_future_priority(self.pre_future_nodes_wight_weight, 0)
            #     print(
            #         f"###(sgdsf) clean {len(self.pre_future_nodes_wight_weight)} path nodes"
            #     )

            # set curr future priority
            get_future_time = -time.time()
            last_nodes_with_weight = self.get_future_access_last_nodes()
            get_future_time += time.time()
            print(
                f"get_future cost {get_future_time:.3f}, get {len(last_nodes_with_weight)} nodes."
            )

            # self.update_pgdsf_future_priority(last_nodes_with_weight, weight_alpha=1)
            # print(f"###(sgdsf) update {len(last_nodes_with_weight)} path nodes")
            compute_future_time = -time.time()
            self.compute_future_priority(last_nodes_with_weight)
            compute_future_time += time.time()
            print(f"compute future cost {compute_future_time:.3f}")

            # self.pre_future_nodes_wight_weight = last_nodes_with_weight

        leaves = self._collect_leaves()
        heapq.heapify(leaves)

        # eviced_max_pgdsf_priority = 0
        # eviced_max_pgdsf_future_priority = 0
        eviced_max_priority = 0

        num_evicted = 0
        while num_evicted < num_tokens and len(leaves):
            x: TreeNode = heapq.heappop(leaves)

            if x == self.root_node:
                break
            if x.lock_ref > 0:
                continue

            # print(f"evict {x.id=} freq: {x.frequency} time:{x.last_access_time}")
            if x.is_gdsf():
                eviced_max_priority = max(eviced_max_priority, x.gdsf_priority)

            # assert x.lock_ref == 0, f"{x.lock_ref=}"

            self.token_to_kv_pool_allocator.free(x.value)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            if len(x.parent.children) == 0:
                heapq.heappush(leaves, x.parent)

        if TreeNode.is_gdsf():
            TreeNode.update_gdsf_time(gdsf_time=eviced_max_priority)

        print(f"#### need evict {num_tokens=}, has evict {num_evicted=}")

    def inc_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.value)
                self.protected_size_ += len(node.value)
                delta -= len(node.value)
            node.lock_ref += 1
            node = node.parent
        return delta

    def inc_lock_ref_nodes(self, nodes: List[TreeNode]):
        if self.disable:
            assert False
            return 0

        if not isinstance(nodes, list):
            nodes = [nodes]

        # print(f"inc_lock_ref_nodes  {[x.id for x in nodes]}")

        # print(f"###inc_lock_ref_nodes {len(nodes)=}")

        delta = 0
        for node in nodes:
            delta += self.inc_lock_ref(node)
        return delta

    def dec_lock_ref(self, node: TreeNode):
        if self.disable:
            return 0

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.value)
                self.protected_size_ -= len(node.value)
                delta += len(node.value)
            node.lock_ref -= 1
            node = node.parent
        return delta

    def dec_lock_ref_nodes(self, nodes: List[TreeNode]):
        if self.disable:
            return 0

        if not isinstance(nodes, list):
            nodes = [nodes]

        delta = 0
        for node in nodes:
            delta += self.dec_lock_ref(node)
        return delta

    def evictable_size(self):
        return self.evictable_size_

    def protected_size(self):
        # protected size refers to the size of the cache that is locked
        return self.protected_size_

    def all_values_flatten(self):
        values = []

        def _dfs_helper(node: TreeNode):
            for _, child in node.children.items():
                values.append(child.value)
                _dfs_helper(child)

        _dfs_helper(self.root_node)
        return torch.concat(values)

    ##### Internal Helper Functions #####
    def _match_prefix_helper(self, node: TreeNode, key: List, **kwargs):
        # update_future = kwargs.get("update_future", False)
        # freq = kwargs.get("freq", None)
        # update_time = kwargs.get("update_time", None)
        just_look = kwargs.get("just_look", None)
        if not just_look:
            node.frequency += 1  # lfu
            node.last_access_time = time.time()  # lru
            # print(f"{node.frequency=} {node.id=}")
            # assert False, f"{node.frequency=}"

        child_key = self.get_child_key_fn(key)

        value = []
        while len(key) > 0 and child_key in node.children.keys():
            child: TreeNode = node.children[child_key]
            if not just_look:
                child.last_access_time = time.time()  # lru
                child.frequency += 1  # lfu
                # print(f"{child.frequency=} {child.id=}")

            prefix_len = self.key_match_fn(child.key, key)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                if TreeNode.is_gdsf() and not just_look:  # pgdsf
                    self.update_gdsf_priority(new_node)
                value.append(new_node.value)
                node = new_node
                break
            else:
                value.append(child.value)
                if TreeNode.is_gdsf() and not just_look:  # pgdsf
                    self.update_gdsf_priority(child)
                node = child
                key = key[prefix_len:]

                if len(key):
                    child_key = self.get_child_key_fn(key)

        return value, node

    def _split_node(self, key, child: TreeNode, split_len: int):
        # new_node -> child
        new_node = TreeNode()
        new_node.children = {self.get_child_key_fn(key[split_len:]): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len]
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:]
        new_node.parent.children[self.get_child_key_fn(key)] = new_node
        return new_node

    def _insert_helper(self, node: TreeNode, key: List, value):
        node.last_access_time = time.time()
        node.frequency += 1
        if len(key) == 0:
            return 0

        child_key = self.get_child_key_fn(key)

        total_prefix_length = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = time.time()
            prefix_len = self.key_match_fn(node.key, key)
            total_prefix_length += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                node = new_node

            if len(key):
                child_key = self.get_child_key_fn(key)

        if len(key):
            new_node = TreeNode()
            new_node.parent = node
            new_node.key = key
            new_node.value = value
            node.children[child_key] = new_node
            self.evictable_size_ += len(value)

            # update node for cache miss node
            # self.update_cache_miss(new_node, len(key))
            if new_node.is_gdsf():
                new_node.gdsf_time = TreeNode.gdsf_time
                alpha = 0
                cur_node: TreeNode = new_node.parent
                while cur_node != self.root_node:
                    alpha += len(cur_node.key)
                    cur_node = cur_node.parent
                beta = len(key)
                self.update_gdsf_cache_miss(new_node, alpha, beta)

        return total_prefix_length

    def _print_helper(self, node: TreeNode, indent: int):
        """Prints the radix tree in a human-readable format."""
        stack = [(node, indent)]
        while stack:
            current_node, current_indent = stack.pop()
            print(
                " " * current_indent,
                len(current_node.key),
                current_node.key[:10],
                f"r={current_node.lock_ref}",
            )
            for key, child in current_node.children.items():
                stack.append((child, current_indent + 2))

                assert key == self.get_child_key_fn(
                    child.key
                ), f"{key=}, {self.get_child_key_fn(child.key)=}"

    def _delete_leaf(self, node):
        for k, v in node.parent.children.items():
            if v == node:
                break
        del node.parent.children[k]
        self.evictable_size_ -= len(node.key)

    def _total_size_helper(self):
        total_size = 0
        stack = [self.root_node]
        while stack:
            current_node = stack.pop()
            total_size += len(current_node.value)
            for child in current_node.children.values():
                if child.evicted:
                    continue
                stack.append(child)
        return total_size

    def _collect_leaves(self):
        ret_list = []
        stack = [self.root_node]

        while stack:
            cur_node = stack.pop()
            if len(cur_node.children) == 0:
                ret_list.append(cur_node)
            else:
                stack.extend(cur_node.children.values())

        return ret_list


def bilinear_interpolation(info, alpha, beta):
    print(f"bilinear_interpolation {alpha=}, {beta=}")

    alpha_values = sorted(set(a for a, _ in info.keys()))
    beta_values = sorted(set(b for _, b in info.keys()))

    # Find the closest lower and upper bounds for alpha and beta
    alpha_l = max([a for a in alpha_values if a <= alpha], default=None)
    alpha_h = min([a for a in alpha_values if a >= alpha], default=None)
    beta_l = max([b for b in beta_values if b <= beta], default=None)
    beta_h = min([b for b in beta_values if b >= beta], default=None)

    print(alpha_l, alpha_h, beta_l, beta_h)

    # return the nearest neighbor's value, If any missing
    if None in (alpha_l, alpha_h, beta_l, beta_h):
        closest = min(info.keys(), key=lambda k: (abs(k[0] - alpha), abs(k[1] - beta)))
        return info[closest]

    T_alphaL_betaL = info.get((alpha_l, beta_l), 0)
    T_alphaH_betaL = info.get((alpha_h, beta_l), 0)
    T_alphaL_betaH = info.get((alpha_l, beta_h), 0)
    T_alphaH_betaH = info.get((alpha_h, beta_h), 0)

    T_l = T_alphaL_betaL + (alpha - alpha_l) / (alpha_h - alpha_l) * (
        T_alphaH_betaL - T_alphaL_betaL
    )
    T_h = T_alphaL_betaH + (alpha - alpha_l) / (alpha_h - alpha_l) * (
        T_alphaH_betaH - T_alphaL_betaH
    )

    T_alpha_beta = T_l + (beta - beta_l) / (beta_h - beta_l) * (T_h - T_l)

    return T_alpha_beta


def test_bilinear():

    # 示例数据
    info = {(100, 300): 2, (150, 300): 3, (100, 400): 4, (150, 400): 5}

    # 预测某个 alpha, beta 的计算时间
    alpha_pred = 120
    beta_pred = 350
    predicted_time = bilinear_interpolation(info, alpha_pred, beta_pred)

    print(f"预测时间: {predicted_time:.4f} 秒")


if __name__ == "__main__":

    test_bilinear()
    exit(0)

    tree = RadixCache(None, None, page_size=1, disable=False)

    def get_all_nodes():

        node_stack = [tree.root_node]
        all_node = []
        while len(node_stack):
            curr_node = node_stack.pop()
            print(curr_node.value)
            all_node.append(curr_node)

            print(type(curr_node.children.values()))
            node_stack.extend(curr_node.children.values())

        return all_node

    tree.insert("Hello")

    all_nodes = get_all_nodes()
    print(f"{len(all_nodes)=} {[x.cache_policy for x in all_nodes]}")
    heapq.heapify(all_nodes)

    tree.insert("Hello_L.A.!")

    while len(all_nodes):
        x = heapq.heappop(all_nodes)
        print(x.last_access_time)

    TreeNode.set_cache_policy("LFU")
    all_nodes = get_all_nodes()
    print(f"{len(all_nodes)=} {[x.cache_policy for x in all_nodes]}")
    heapq.heapify(all_nodes)

    all_nodes = get_all_nodes()
    print(f"{len(all_nodes)=} {[x.cache_policy for x in all_nodes]}")

    tree.insert("Hello_L.A.!")
    # tree.insert("Hello_world! Happy")
    # tree.insert("I love you!")
    tree.pretty_print()

    # print(tree.match_prefix("I love you! aha"))

    # def evict_callback(x):
    #    print("evict", x)
    #    return len(x)

    # tree.evict(5, evict_callback)
    # tree.evict(10, evict_callback)
    # tree.pretty_print()
