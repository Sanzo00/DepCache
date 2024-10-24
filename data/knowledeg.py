import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
from datasets import load_dataset, concatenate_datasets
from typing import Tuple, List

path = 'dataset'
path_nodes = f'{path}/nodes'
path_edges = f'{path}/edges'


def step_one():
   dataset = load_dataset("rmanluo/RoG-webqsp")
   dataset = concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])

   os.makedirs(path_nodes, exist_ok=True)
   os.makedirs(path_edges, exist_ok=True)

   for i in tqdm(range(len(dataset))):
       nodes = {}
       edges = []
       for tri in dataset[i]['graph']:
           h, r, t = tri
           h = h.lower()
           t = t.lower()
           if h not in nodes:
               nodes[h] = len(nodes)
           if t not in nodes:
               nodes[t] = len(nodes)
           edges.append({'src': nodes[h], 'edge_attr': r, 'dst': nodes[t]})
       nodes = pd.DataFrame([{'node_id': v, 'node_attr': k} for k, v in nodes.items()], columns=['node_id', 'node_attr'])
       edges = pd.DataFrame(edges, columns=['src', 'edge_attr', 'dst'])

       nodes.to_csv(f'{path_nodes}/{i}.csv', index=False)
       edges.to_csv(f'{path_edges}/{i}.csv', index=False)


def generate_split():
   dataset = load_dataset("rmanluo/RoG-webqsp")

   train_indices = np.arange(len(dataset['train']))
   val_indices = np.arange(len(dataset['validation'])) + len(dataset['train'])
   test_indices = np.arange(len(dataset['test'])) + len(dataset['train']) + len(dataset['validation'])

   print("# train samples: ", len(train_indices))
   print("# val samples: ", len(val_indices))
   print("# test samples: ", len(test_indices))

   os.makedirs(f'{path}/split', exist_ok=True)

   with open(f'{path}/split/train_indices.txt', 'w') as file:
       file.write('\n'.join(map(str, train_indices)))

   with open(f'{path}/split/val_indices.txt', 'w') as file:
       file.write('\n'.join(map(str, val_indices)))

   with open(f'{path}/split/test_indices.txt', 'w') as file:
       file.write('\n'.join(map(str, test_indices)))


def step_two():
   dataset = load_dataset("rmanluo/RoG-webqsp")
   dataset = concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])
   
   all_data = []
   
   for index in tqdm(range(len(dataset))):
       nodes = pd.read_csv(f'{path_nodes}/{index}.csv')
       edges = pd.read_csv(f'{path_edges}/{index}.csv')
       
       node_id_to_attr = dict(zip(nodes.node_id, nodes.node_attr))
       
       triplets = []
       for _, edge in edges.iterrows():
           src_node = node_id_to_attr[edge.src]
           dst_node = node_id_to_attr[edge.dst]
           relation = edge.edge_attr
           triplet = [src_node, relation, dst_node]
           triplets.append(triplet)

       data_item = {
           'id': index,
           'question': dataset[index]['question'],
           'answer': dataset[index]['answer'],
           'graph': triplets
       }
       all_data.append(data_item)
   
   with open('webqsp_data.json', 'w', encoding='utf-8') as f:
       json.dump(all_data, f, ensure_ascii=False, indent=2)


def get_webqsp_questions_answers() -> Tuple[List[str], List[str]]:
   with open('webqsp_data.json', 'r', encoding='utf-8') as f:
       data = json.load(f)
   
   questions = [item['question'] for item in data]
   answers = [item['answer'] for item in data]
   
   return questions, answers


def checkanswer(prediction, ground_truth, verbose=False):
   prediction = prediction.lower()
   if not isinstance(ground_truth, list):
       ground_truth = [ground_truth]
   labels = []
   for instance in ground_truth:
       flag = True
       if isinstance(instance, list):
           flag = False
           instance = [i.lower() for i in instance]
           for i in instance:
               if i in prediction:
                   flag = True
                   break
       else:
           instance = instance.lower()
           if instance not in prediction:
               flag = False
       labels.append(int(flag))
   if verbose:
       print(f'\nprediction: {prediction}, \nground_truth: {ground_truth}, \nlabels: {labels}\n')
   return labels


def get_accuracy(labels, info=None):
   tt = 0
   for label in labels:
       if 0 not in label and 1 in label:
           tt += 1
   acc = tt / len(labels)
   if info:
       print(f"{info} accuracy {acc}\n")
   return acc


# if __name__ == '__main__':
#    step_one()
#    step_two()
#    generate_split()

#    questions, answers = get_webqsp_questions_answers()
   
#    print(f"Total number of QA pairs: {len(questions)}")
#    print("\nExample QA pairs:")
#    for i in range(3):
#        print(f"\nQuestion {i+1}: {questions[i]}")
#        print(f"Answer {i+1}: {answers[i]}")
   