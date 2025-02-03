import requests
# from sglang.utils import print_highlight

# Launch A Server
# python -m sglang.launch_server --model-path /home/hdd/model/Meta-Llama-3-8B-Instruct --port 31000 --host 127.0.0.1 --device cuda --base-gpu-id 1 --log-level info --tp 1  --disable-overlap-schedule

# Send A Request

url = "http://localhost:30000/v1/chat/completions"

data = {
    # "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "model": "/home/hdd/model/Meta-Llama-3-8B-Instruct",
    "messages": [{
        "role": "user",
        "content": "What is the Beijing?"
    }],
}

response = requests.post(url, json=data)
# print_highlight(response.json())
print(response.json())
