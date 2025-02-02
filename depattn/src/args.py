from dataclasses import dataclass, field, fields  # noqa
from typing import Any, Dict, List, Optional, Literal  # noqa


@dataclass
class DataArgs:
    train_fp: str
    eval_fp: str
    train_method: Literal["sft", "block", "dep", "dep_prompt",
                          "dep_prompt_new"]
    train_prompt: bool = field(default=False)
    max_length: int = field(default=8 * 1024)


@dataclass
class ModelArgs:
    model_name: str
    model_log_name: str
