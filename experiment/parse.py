
import re

def parse_num(filename, names):
  all_times = [[] for _ in range(len(names))]
  with open(filename) as f:
    while True:
      line = f.readline()
      if not line:
        break
      # print(line)
      cnt = 0
      for name in names:
        if line.find(name) >= 0:
          cnt += 1
      if cnt != len(names):
        continue

      line = line[line.find(names[0]):]

      nums = re.findall(r"\d+\.?\d*", line)

      assert len(nums) == len(names)
      for i, x in enumerate(nums):
        all_times[i].append(float(x))
  return all_times

import numpy as np



def parse_num1(filename, names):
  all_times = [[] for _ in range(len(names))]
  with open(filename) as f:
    while True:
      line = f.readline()
      if not line:
        break
      # print(line)
      cnt = 0
      for name in names:
        if line.find(name) >= 0:
          cnt += 1
      if cnt != len(names):
        continue

      line = line[line.find(names[0]):]

      nums = re.findall(r"\d+\.?\d*", line)

      assert len(nums) == len(names)
      for i, x in enumerate(nums):
        all_times[i].append(x)
  return all_times

import numpy as np



# query: 1, query_time: 6.364755630493164, run_time: 14.671732664108276




def parse_all_time(filename):
  all_times = parse_num(filename, ["time cost", "retrieve", "generate"])
  all_times = np.array(all_times)

  retrieve_rate = all_times[1] / all_times[0]
  generate_rate = all_times[2] / all_times[0]

  print(f'query: {len(retrieve_rate)}')

  print(f'retrieve_rate: {np.average(retrieve_rate):.3f}, {np.var(retrieve_rate):.3f}')
  print(f'generate_rate: {np.average(generate_rate):.3f}, {np.var(generate_rate):.3f}')  



def proces(all_times):
  ret = [[], []]
  ret[0] = [int(x) for x in all_times[0]]
  ret[1] = [float(x) for x in all_times[1]]
  return ret

if __name__ == '__main__':
  # print('openai:')
  # parse_all_time('nohup_kv.log')
  
  # print('llama2-13b:')
  # parse_all_time('llama2-13b-kg_vector.log')

  # print('llama2-13b:')
  # parse_all_time('llama2-13b_kg_vector_similar-0.9.log')

  arrs = []

  for f in ['llama2-13b-kg_vector.log', 'llama2-13b_kg_vector_similar-0.9.log', 'llama2-13b_kg_vector_similar-0.8.log', 'llama2-13b_kg_vector_similar-0.7-2.log', 'llama2-13b_kg_vector_similar-0.6-2.log', 'llama2-13b_kg_vector_similar-0.5-2.log']:

    all_times = parse_num(f, ["query", "query_time", "run_time"])
    all_times = proces(all_times)

    arrs.append(all_times)

  
  for x in arrs:
    print(len(x[0]))

  
  union_set = set(arrs[0][0]).intersection(*[arr[0] for arr in arrs[1:]])
  # print(union_set)
  print(len(union_set))

  for x in arrs:
    tot = 0
    for i,j in zip(x[0], x[1]):
      if i in union_set:
        tot += j
    print(f'{tot:.2f}')

    





  # all_times = parse_num(f1, ["retrieve", "embedding", "query"])
  # all_times = parse_num(f1, ["retrieve", "extract", "query", "build_node"])
  

  

  




    