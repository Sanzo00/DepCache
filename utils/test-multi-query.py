import os
import argparse


def create_dir(path=None):
    if path and not os.path.exists(path):
        os.makedirs(path)


# def grep_str(filename, search_string = "Processing nodes: 100%"):
def grep_str(filename, search_string=" 100%"):
    # print(filename, os.path.isfile(filename))
    if os.path.isfile(filename) and search_string not in open(filename).read():
        print(f"{filename} 不包含 \"{search_string}\"")
        return 1
    return 0


def start_query(model_name, num_query):
    llm_env = OllamaEnv(llm_mode_name=model_name)
    log_file = f'./log/{model_name}_{num_query}.log'

    with open(log_file, 'a+') as f:
        for j in range(num_query):
            query = 'who are you, and tell me a love story.'
            response = llm_env.complete(query)
            f.write(f'query: {query}\nresponse: {response}\n')


import multiprocessing
import os
from utils.llm_env import OllamaEnv

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--proc',
                        type=int,
                        default=10,
                        help='Number of processes')
    parser.add_argument('--num',
                        type=int,
                        required=True,
                        help='the number of query')
    args = parser.parse_args()

    print(args)

    # use mulitprocessing
    nproc = args.proc
    n_query = args.num
    # the range of nodes processed

    step = (n_query + nproc - 1) // nproc

    model_names = [
        "llama2:latest",
        "llama2:latest",
        "llama2:latest",
        "llama2:latest",
        "llama2:latest",
        "gemma:7b",
        "gemma:latest",
        "llama2:13b",
        "mistral:7b",
        "mixtral:8x7b",
        "vicuna:13b",
        "vicuna:33b",
        "vicuna:latest",
    ] * 2
    print(model_names)

    pool = multiprocessing.Pool(processes=args.proc)

    # 启动工作进程
    for i in range(nproc):
        pool.apply_async(start_query, args=(model_names[i], args.num))

    pool.close()
    pool.join()

    # #################### generate kg nodes and edges
    # not_finish_count = 0
    # files = []
    # for idx, i in enumerate(range(0, n_query, step)):
    #     endi = min(n_query, i + step)
    #     llm_env = OllamaEnv(llm_mode_name=model_names[idx])
    #     for j in range(i, endi):
    #         query = 'who are you, and tell me a love story.'
    #         response = llm_env.complete(query)
    #         print(f'query: {query}\nresponse: {response}\n')
