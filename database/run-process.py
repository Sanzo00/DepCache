import os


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


import argparse

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--proc',
                        type=int,
                        default=10,
                        help='Number of processes')
    parser.add_argument('--start', type=int, required=True, help='start nodes')
    parser.add_argument('--end', type=int, required=True, help='end nodes')
    parser.add_argument('--data', type=str, required=True, help='vector or kg')
    parser.add_argument('--process', action='store_true', help='')
    parser.add_argument('--retry', action='store_true', help='')
    args = parser.parse_args()

    print(args)

    # use mulitprocessing
    nproc = args.proc

    # the range of nodes processed
    start, end = args.start, args.end

    step = (end - start + nproc - 1) // nproc

    home_dir = os.path.expanduser("~")
    log_dir = os.path.join(home_dir, "./rag-cache/database/log")
    create_dir(log_dir)

    #################### generate kg nodes and edges
    not_finish_count = 0
    files = []
    for i in range(start, end, step):
        endi = min(end, i + step)
        cmd = f'nohup python process_rgb_data.py --start {i} --end {endi} --data {args.data} > {log_dir}/{args.data}-{i}-{endi}.log 2>&1 &'
        if args.process:
            print(cmd)
            os.system(cmd)

        if args.data == 'vector':
            ret = grep_str(f'{log_dir}/{args.data}-{i}-{endi}.log',
                           "Generating embeddings: 100%")
        elif args.data == 'kg':
            ret = grep_str(f'{log_dir}/{args.data}-{i}-{endi}.log',
                           "Processing nodes: 100%")
        else:
            raise NotImplementedError
        not_finish_count += ret
        if ret:
            files.append(f'{log_dir}/{args.data}-{i}-{endi}.log')
            if args.retry:
                cmd = f'nohup python process_rgb_data.py --start {i} --end {endi} --data {args.data} >> {log_dir}/{args.data}-{i}-{endi}.log 2>&1 &'
                print(cmd)
                os.system(cmd)

    print(f"\n{not_finish_count} not finish.")
    for file in files:
        print(file)
