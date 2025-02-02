import os
import sys

import torch
from torch import nn  # noqa
from torch.nn import functional as F
from torch.utils.data import Dataset

# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import (
    Trainer,
    TrainerCallback,
    AutoTokenizer,
    PreTrainedTokenizer,
    # PreTrainedModel,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    HfArgumentParser,
    #   TrainerState, TrainerControl, TrainerCallback, AutoConfig, LlamaConfig
)

from typing import Any, Dict, List, TypedDict, Union, Tuple, Optional  # noqa

from src.data.sft import get_dataset as get_dataset_sft
from src.data.block import get_dataset as get_dataset_block
from src.data.dep import get_dataset as get_dataset_dep
from src.data.dep_prompt import get_dataset as get_dataset_prompt
from src.data.dep_prompt_new import get_dataset as get_dataset_prompt_new

from src.args import ModelArgs, DataArgs
from llama_index.core.utils import print_text
from utils.base import get_date_now
# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
sys.path.append(".")


def _collator(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_length = max([f["input_ids"].size(-1) for f in features])
    for f in features:
        pad_length = max_length - f["input_ids"].size(-1)
        if pad_length != 0:
            f["input_ids"] = F.pad(input=f["input_ids"],
                                   pad=[0, pad_length],
                                   mode="constant",
                                   value=tokenizer.pad_token_id)
            f["labels"] = F.pad(input=f["labels"],
                                pad=[0, pad_length],
                                mode="constant",
                                value=-100)
            f["attention_mask"] = F.pad(input=f["attention_mask"],
                                        pad=[0, pad_length, 0, pad_length],
                                        mode="constant",
                                        value=torch.finfo(
                                            f["attention_mask"].dtype).min)
    batch = {}
    for k in {"input_ids", "attention_mask", "labels"}:
        tensors = [f[k] for f in features]
        batch[k] = torch.cat(tensors=tensors, dim=0)
    return batch


def data_collator(features: List[Dict[str, Any]],
                  return_tensors: Optional[bool] = False) -> Dict[str, Any]:
    # for k in features[0]:
    #     print(f"{k}: ", features[0][k].size())
    if len(features) == 1:
        return features[0]
    return _collator(features=features)


class CustomCallback(TrainerCallback):

    def on_step_end(self, args, state, control, **kwargs):
        print(f"Step {state.global_step} output:")
        output = kwargs['outputs']
        logits = output.logits if hasattr(output, 'logits') else None
        if logits is not None:
            print(logits)


if __name__ == '__main__':
    parser = HfArgumentParser([TrainingArguments, ModelArgs, DataArgs])
    train_args, model_args, data_args = parser.parse_args_into_dataclasses()
    train_args: TrainingArguments
    model_args: ModelArgs
    data_args: DataArgs

    output_dir_with_timestamp = os.path.join(
        train_args.output_dir, f'{model_args.model_log_name}-{get_date_now()}')
    # print('output_dir_with_timestamp', output_dir_with_timestamp)
    train_args.output_dir = output_dir_with_timestamp
    train_args.logging_dir = output_dir_with_timestamp
    train_args.run_name = output_dir_with_timestamp

    print_text(f"##### train_args:\n {train_args}\n\n", color='green')
    print_text(f"##### model_args:\n {model_args}\n", color='green')
    print_text(f"##### data_args:\n {data_args}\n", color='green')

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_args.model_name, use_fast=False)
    print_text("load tokenizer is done!\n", color='green')

    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_args.model_name,
        trust_remote_code=False,
        use_cache=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2"
        if data_args.train_method == "sft" else "sdpa",
        # device_map="auto"
    )
    print_text("load model is done!\n", color='green')

    # exit(0)

    with train_args.main_process_first(desc="Load dataset: ", local=True):
        if data_args.train_method == "sft":
            train_dataset: Dataset = get_dataset_sft(
                fp=data_args.train_fp, max_length=data_args.max_length)
            eval_dataset: Dataset = get_dataset_sft(
                fp=data_args.eval_fp, max_length=data_args.max_length)
        elif data_args.train_method == 'block':
            train_dataset: Dataset = get_dataset_block(
                fp=data_args.train_fp,
                max_length=data_args.max_length,
                tokenizer=tokenizer,
                train_prompt=data_args.train_prompt)
            eval_dataset: Dataset = get_dataset_block(
                fp=data_args.train_fp,
                max_length=data_args.max_length,
                tokenizer=tokenizer,
                train_prompt=data_args.train_prompt)
        elif data_args.train_method == 'dep':
            train_dataset: Dataset = get_dataset_dep(
                fp=data_args.train_fp,
                max_length=data_args.max_length,
                tokenizer=tokenizer,
                train_prompt=data_args.train_prompt)
            eval_dataset = train_dataset
            # eval_dataset: Dataset = get_dataset_dep(
            #     fp=data_args.train_fp,
            #     max_length=data_args.max_length,
            #     tokenizer=tokenizer,
            #     train_prompt=data_args.train_prompt)

        elif data_args.train_method == 'dep_prompt':
            train_dataset: Dataset = get_dataset_prompt(
                fp=data_args.train_fp,
                max_length=data_args.max_length,
                tokenizer=tokenizer,
                train_prompt=data_args.train_prompt)
            eval_dataset = train_dataset

        elif data_args.train_method == 'dep_prompt_new':
            train_dataset: Dataset = get_dataset_prompt_new(
                fp=data_args.train_fp,
                max_length=data_args.max_length,
                tokenizer=tokenizer,
                train_prompt=data_args.train_prompt)
            eval_dataset = train_dataset

        else:
            raise NotImplementedError

    print('load dataset is done!')
    model.train()
    trainer = Trainer(
        model=model,
        args=train_args,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer,
                                             padding=True,
                                             max_length=data_args.max_length,
                                             pad_to_multiple_of=8,
                                             label_pad_token_id=-100,
                                             return_tensors="pt")
        if data_args.train_method == "sft" else data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        # callbacks=[CustomCallback()]
    )
    print_text("start training...\n", color='green')
    trainer.train()
