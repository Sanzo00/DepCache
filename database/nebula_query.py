import time
# import uuid
import argparse
from database.nebulagraph import NebulaDB
# from database.milvus import MilvusDB
# from utils.llm_env import OpenAIEnv, OllamaEnv
# from utils.extract import TripletExtractor

# from llama_index.readers.wikipedia import WikipediaReader
# from llama_index.core import (VectorStoreIndex, KnowledgeGraphIndex)

# import os
# import json
# from llama_index.core import (
#     Document,
#     #   get_response_synthesizer
# )
# import multiprocessing

import numpy as np


def query_time(
    nebula_db,
    entities,
):
    all_time = []
    for en in entities:
        start_time = time.time()
        ret = nebula_db.get_rel_map(en)
        end_time = time.time()
        all_time.append(end_time - start_time)
        print(f'{en} rel_map:', ret)
        print(len(ret.keys()), len(ret.values()[0]))
        print(f"{en} cost {end_time-start_time:.3f}")

    print('all query time: ', [f'{x:.2f}' for x in all_time])
    print('avg:', np.average(all_time))
    print('sum:', np.sum(all_time))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    args = parser.parse_args()
    print(args)

    # logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # train_entities = ['Arthur Bartlett Maurice', 'Fred Evans ( boxer )', 'Hollywood Walk of Fame', 'Adam Wainwright', 'Yoon Nung-min', 'LÃ¡szlÃ³ Fuchs', 'Patrick Kombayi', 'Greg Urwin', '2016 Masters ( snooker )', 'Leiner']

    # val_entities = ['Wasim Sajjad', 'Meringa Sugar Experiment Station', 'Bill Jessup', 'Potamus Park', 'Doctor Decherd', 'On Trial ( 1928 film )', 'Aleksandr Yuryevich Shchukin', 'West African CFA franc', 'Modal Soul Classics II', 'Digital Games Research Association']

    # val_entities = [['Wasim Sajjad'], ['Meringa Sugar Experiment Station'], ['Bill Jessup'], ['wasim sajjad']]

    val_entities = [['Wasim Sajjad'], ['Meringa Sugar Experiment Station'],
                    ['Bill Jessup'], ['wasim sajjad']]

    q1 = "Which company won Yahoo Finance's 2022 'Company of the Year' Award?"
    q1_entity = [
        'Honoree', 'Yahoo', 'Award', 'Year', 'Recognition', 'Google',
        'Organization', 'Company', 'Company of the Year Award', 'Finance',
        'Yahoo Finance', 'Financial', '2022', 'Winner', 'Award Winner'
    ]

    q2 = "How much did Elon Musk bought Twitter?"
    q2_entity = [
        'Twitter', 'Musk', 'Elon', 'Acquisition', 'media', 'expense',
        'platform', 'financial', 'tech giant', 'Elon Musk',
        'Social media platform', 'Purchase', 'buyout', 'Social', 'transaction',
        'entrepreneur', 'financial transaction', 'tech', 'giant', 'Cost'
    ]

    nebula_db = NebulaDB('kelm_1m')
    nebula_db.info()
    query_time(nebula_db, [q1_entity, q2_entity])

    nebula_db = NebulaDB('rgb_llama2_70b')
    nebula_db.info()
    query_time(nebula_db, [q1_entity, q2_entity])

    # val_entities = [['Wasim Sajjad', 'Meringa Sugar Experiment Station', 'Bill Jessup','wasim sajjad']]
    # # query_time(nebula_db, val_entities)

    # test_entities = ['Dawid Kudła', 'BM Neptuno', 'Zaza ( 1923 film )', 'Gunnar Jervill', 'Modern pentathlon at the 1936 Summer Olympics', 'Émile Kleber', '1996 Oman cyclone', 'Art for Obama', 'Uma Roy', 'Gold Medal Award for Distinguished Archaeological Achievement']

    # # query_time(nebula_db, test_entities)
