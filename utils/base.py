import os
from typing import List, Dict
import json
import datetime
import re


def get_date_now():
    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")
    return datetime_string


def is_file_processed(log_file, doc_id):
    if not os.path.exists(log_file):
        return False

    with open(log_file, 'r') as log_file:
        processed_ids_line = log_file.readline().strip()

    if processed_ids_line:
        processed_ids = set(processed_ids_line.split(','))
    else:
        processed_ids = set()

    return doc_id in processed_ids


def append_log(log_file, stuff):
    with open(log_file, 'a') as out:
        if os.path.getsize(log_file) > 0:
            out.write(f",{stuff}")
        else:
            out.write(stuff)


def file_exist(path):
    return os.path.exists(path)


def isfile(path):
    return os.path.isfile(path)


def create_dir(path=None):
    if path and not file_exist(path):
        os.makedirs(path)


def parse_num(filename, mode, type=float, num=1, start=False):
    assert file_exist(filename), f'{filename} not exist!'
    assert isfile(filename), f'{filename} not a file!'

    ret = []
    with open(filename) as f:
        for line in f.readlines():
            if line.find(mode) >= 0:
                if start:
                    numbers = re.findall(r"\d+\.?\d*", line[line.find(start):])
                else:
                    numbers = re.findall(r"\d+\.?\d*", line[line.find(mode):])
                numbers = [type(x) for x in numbers][:num]
                ret.append(numbers if len(numbers) > 1 else numbers[0])
    return ret


def parse_str(filename, start, end=None):
    assert file_exist(filename), f'{filename} not exist!'
    assert isfile(filename), f'{filename} not a file!'

    ret = []
    with open(filename) as f:
        for line in f.readlines():
            if line.find(start) >= 0:
                start_idx = len(start) + line.index(start)
                end_idx = -1 if not end else line.index(end)
                ret.append(line[start_idx:end_idx])
    return ret


def read_json(file_path: str):
    assert file_exist(file_path), file_path
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data


def save_to_json(file_path: str, data):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    print(f"save {len(data)} items to {file_path}")


def read_jsonl(file_path: str) -> List[Dict]:
    assert file_exist(file_path)
    with open(file_path, "r") as file:
        instances = [json.loads(line.strip()) for line in file if line.strip()]
    return instances


def save_to_jsonl(file_path: str, data):
    with open(file_path, 'w', encoding='utf-8') as file:
        for item in data:
            # json.dump(data, file, ensure_ascii=False, indent=2)
            file.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"save {len(data)} items to {file_path}")


def escape_str(value: str) -> str:
    if not value or len(value) == 0:
        return value

    patterns = {
        '"': "",
        '{': "",
        '}': "",
    }
    for pattern in patterns:
        if pattern in value:
            value = value.replace(pattern, patterns[pattern])
    if value[0] == " " or value[-1] == " ":
        value = value.strip()
    value = ' '.join(value.split())
    return value


class RunInfo:

    def __init__(self):
        self.run_info = {}

    def insert(self, **kv_args):
        for k, v in kv_args.items():
            if k not in self.run_info:
                self.run_info[k] = []
            self.run_info[k].append(v)

    def update(self, run_info):
        self.run_info.update(run_info)

    def get(self):
        return self.run_info

    def get_item(self, key):
        return self.run_info.get(key, None)

    def clear(self):
        self.run_info.clear()


def extract_json_str(text: str) -> str:
    """Extract JSON string from text."""
    # NOTE: this regex parsing is taken from langchain.output_parsers.pydantic
    match = re.search(r"\{.*\}", text.strip(),
                      re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract json string from output: {text}")
    return match.group()
