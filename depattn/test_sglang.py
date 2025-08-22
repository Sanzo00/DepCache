import json

import requests

"""
Step1: Launch A Server
python -m sglang.launch_server --model-path /home/hdd/model/Meta-Llama-3-8B-Instruct --port 31000 --host 127.0.0.1 --device cuda --base-gpu-id 1 --log-level info --tp 1  --disable-overlap-schedule

Step2: Send A Request
python test_sglang.py | jq
"""

# url = "http://localhost:30000/generate"
url = "http://localhost:30000/v1/chat/completions"

system_text = "System prompt example"
context_texts = [
    ["job1 -> job2", "job1 -> job3"],
    ["surger1 -> surger2", "surger1 -> surger3"],
]
query_text = "Query example"
ans_text = "Answer example"


normal_req = {
    # "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "model": "/home/hdd/model/Meta-Llama-3-8B-Instruct",
    "messages": [{"role": "user", "content": "What is the Beijing?"}],
    "temperature": 0,
    "max_tokens": 10,
}

depcache_req = {
    # "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "model": "/home/hdd/model/Meta-Llama-3-8B-Instruct",
    "temperature": 0,
    "max_tokens": 10,
    "depcache_info": {
        "context": context_texts,
        "system": system_text,
        "query": query_text,
    },
    "messages": [
        {
            "role": "user",
            "content": "What is the Beijing?",
        }
    ],
}


# response = requests.post(url, json=normal_req)
response = requests.post(url, json=depcache_req)

print(json.dumps(response.json(), indent=2, ensure_ascii=False))
