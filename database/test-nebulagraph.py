# import os
# from typing import Any, Callable, Dict, List, Optional, Set, Tuple
# from typing import Any, Dict, List, Optional, Tuple
# from llama_index.core import StorageContext
# from llama_index.core import KnowledgeGraphIndex
# from llama_index.core.graph_stores.nebula import NebulaGraphStore
# from llama_index.legacy.graph_stores.nebulagraph import NebulaGraphStore

import re

import numpy as np

# from utils.openai_env import service_context
# from llama_index.core import load_index_from_storage
from llama_index.core.utils import print_text

from database.nebulagraph import NebulaDB
from utils.base import read_json
from utils.extract_subgraph import filter_pr_rels

# from nebula3.common.ttypes import ErrorCode
# from nebula3.gclient.net import Connection
# from nebula3.gclient.net.SessionPool import SessionPool
# from nebula3.Config import SessionPoolConfig
# from nebula3.gclient.net import ConnectionPool
# from nebula3.Config import Config
# from nebula3.common import *
# import json
# from utils.base import file_exist
from utils.llm_env import EmbeddingEnv
from utils.pruning import semantic_pruning, semantic_pruning_triplets

# import sys
# sys.path.append('.')
# sys.path.append('..')

# from database.FormatResp import print_resp
# import time
# from database.utils import *

# from utils.utils import create_dir
# from llama_index.core.schema import (
#     # BaseNode,
#     # MetadataMode,
#     # NodeWithScore,
#     # QueryBundle,
#     # TextNode,
# )

# from llama_index.core.retrievers import (
#     KnowledgeGraphRAGRetriever, )


fmt = "\n=== {:30} ===\n"


def test_save_triplets(db: NebulaDB):
    # NameList = ['llama27btest','llama213btest','llama270btest','chatgpttest','rebeltest','vicuna7btest','vicuna33btest','vicuna13btest']
    db.save_triplets()


def test_generate_embedding_for_triplets(db: NebulaDB):
    triplet2id, embeddings = db.generate_embedding()

    embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5", embed_batch_size=10)

    idx = 0
    for triplet_str, embedding in zip(triplet2id, embeddings):
        # triplet_str = ' '.join(triplet)
        embedding1 = np.array(embed_model.get_embedding(triplet_str), dtype=float)
        # print(sum(embedding1 - embedding))
        # print(embedding)
        # print(embedding1)
        assert np.allclose(embedding1, embedding, atol=1e-4)
        print(f"check idx {idx} embedding")
        idx += 1

    print(len(triplet2id), embeddings.shape)


def test_rel_map(db: NebulaDB):
    entities = ["Lebron james", "James"]
    entities = ["Lebron james"]
    entities = ["Lakers", "James"]
    entities = ["James", "Lakers"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    print_text(f"rel_map: {rel_map}\n", color="yellow")
    print_text(f"rel_map has {len(rel_map)} entities, {rel_map.keys()}\n", color="red")


def test_clean(db: NebulaDB):
    entities = ["James", "Lakers"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    print_text(f"rel_map: {rel_map}\n", color="yellow")

    knowledge_sequence = db.get_knowledge_sequence(rel_map)
    print_text(f"\nknowledge_sequence: {knowledge_sequence}\n", color="yellow")

    clean_knowledge_sequence = db.clean_kg_sequences(knowledge_sequence)
    print_text(
        f"\nclean_knowledge_sequence: {clean_knowledge_sequence}\n", color="yellow"
    )

    clean_rel_map = db.clean_rel_map(rel_map)
    print_text(f"\nclean_rel_map: {clean_rel_map}\n", color="yellow")


def test_build_nodes(db: NebulaDB):
    entities = ["Lakers"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map1 = db.clean_rel_map(rel_map)
    kg_seq1 = [seq for _, seqs in rel_map1.items() for seq in seqs]
    print_text(f"\nkg_seq1: {kg_seq1}\n", color="yellow")

    entities = ["James"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map2 = db.clean_rel_map(rel_map)
    kg_seq2 = db.get_knowledge_sequence(rel_map)
    kg_seq2 = db.clean_kg_sequences(kg_seq2)
    print_text(f"\nkg_seq2: {kg_seq2}\n", color="yellow")

    assert len(set(rel_map1.keys()) & set(rel_map2.keys())) == 0
    all_rel_map = {**rel_map1, **rel_map2}
    all_kg_seq = kg_seq1 + kg_seq2

    print(f"all_rel_map: {len(all_rel_map)}")
    print(f"all_kg_seq: {len(all_kg_seq)}")
    # print_text(f"\nall_rel_map: {all_rel_map}\n", color='yellow')
    # print_text(f"\nall_kg_seq: {all_kg_seq}\n", color='yellow')

    nodes = db.build_nodes(all_rel_map, all_kg_seq)
    print_text(f"\nnodes: {nodes}\n", color="blue")


def test_parse_2_hop_rel(db: NebulaDB):
    rels = [
        "U.s. <-Was beaten by- Japan <-Best motion picture - non english language- Drive my car",
        "U.s. -Unreasonably suppressing-> Tiktok <-Used in video- Blade runner 2049 - synthwave goose",
    ]

    # U.s. <-Was beaten by- Japan <-Best motion picture - non english language- Drive my car
    # U.s. -Unreasonably suppressing-> Tiktok <-Used in video- Blade runner 2049 - synthwave goose

    triplets, rel_to_entities = db.two_hop_parse_multi_triplets(rels)

    print(triplets)

    # [('Japan', 'Was beaten by', 'U.s.'), ('non english language- Drive my car', 'Best motion picture ', 'Japan')]

    # if not questions:
    #     questions = """Elon musk <-Led by- Team -Play-> Next time
    # Elon musk <-Reports to- Linda yaccarino -Is-> The new ceo of twitter
    # Shaw <-Found work for- Lee <-Followed- Shaw's mother
    # Shaw <-Found work for- Lee -Is-> Harry higgs
    # Shaw <-Found work for- Lee -Will be-> Star
    # Shaw -Dropped-> George -Has-> No vacation days left
    # Shaw -Agreed to-> Marriage -Took place-> Covent garden
    # Shaw -Agreed to-> Marriage <-Beautiful music- Mitchell
    # Shaw -Was tempted by-> Fascism <-Suffered under- Pinocchio
    # """

    entities = ["Twitter", "Elon musk"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    clean_map = db.clean_rel_map(rel_map)
    kg_seqs = db.get_knowledge_sequence(clean_map)
    print_text(f"kg_seqs: {len(kg_seqs)} word {len(str(kg_seqs))}\n", color="red")

    print_text(f"\nclean_map: {clean_map}\n", color="yellow")

    all_triplets = set()
    for keyword, rels in clean_map.items():
        # print('###', keyword)
        # for rel in rels:
        #     print(rel)
        #     result = db.two_hop_parse_triplets(rel)
        # if result:
        #     print(result)
        # else:
        #     print(f"No match found for query: {rel}")

        triplets, rel_to_entities = db.two_hop_parse_multi_triplets(rels)

        # print(triplets)

        # for triplet in triplets:
        #     print(triplet)
        # print(len(triplets))
        all_triplets.update(triplets)

    print_text(
        f"all_triplets {all_triplets} {len(all_triplets)} word {len(str(all_triplets))}\n",
        color="red",
    )

    all_triplets2 = db.rel_map_to_triplets(clean_map=clean_map)
    all_triplets3 = db.kg_seqs_to_triplets(kg_seqs=kg_seqs)

    print_text(
        f"all_triplets2 {len(all_triplets2)} word {len(str(all_triplets2))}\n",
        color="red",
    )
    print_text(
        f"all_triplets3 {len(all_triplets3)} word {len(str(all_triplets3))}\n",
        color="red",
    )

    assert all_triplets == all_triplets2 == all_triplets3


def test_semantic_pruning(nebula_db: NebulaDB):
    # q1_entity = [
    #     'Top two contestants', 'Finale', "America's Got Talent", 'Top',
    #     'Contestants', 'Season 17', 'Talent'
    # ]

    q1_entity = [
        "Top two contestants",
        "Finale",
        "America's Got Talent",
        "Talent",
        "Top",
        "Contestants",
        "Season 17",
    ]

    question = (
        "Who were the top two contestants in the America's Got Talent Season 17 finale?"
    )

    # q1_entity = ['Wallis', 'Susie', 'Susie wallis', 'Film', 'Actress', 'Movie star', 'Motion picture', 'Flick', 'Movie', 'Searches', 'Star', 'Susie searches', 'Picture', 'Motion']

    # question = "Who stars as Susie Wallis in Susie Searches?"

    # # ['Kiersey Clemons']

    # q1_entity = ['New', 'Who', 'Doctor who', 'Companion', 'Doctor', 'Character']
    # question = "Who is the Doctor's new companion in Doctor Who?"

    # question =  "Who will be playing the role of Billy Batson in Shazam! Fury of the Gods?"

    # q1_entity = ['Shazam', 'Divine beings', 'Cosmic', 'Actor', 'Deities', 'Batson', 'Entities', 'Supreme', 'Fury', 'Beings', 'Gods: deities', 'Billy', 'Divine', 'Gods', 'Billy batson', 'Supreme beings', 'Casting', 'Cosmic entities', 'Fury of the gods']

    rel_map = nebula_db.get_rel_map(q1_entity, limit=3000)

    # for k, v in rel_map.items():
    #     print('############', k)
    #     for rel in v:
    #         print(rel)
    # print()

    clean_rel_map = nebula_db.clean_rel_map(rel_map)
    knowledge_sequence = nebula_db.get_knowledge_sequence(clean_rel_map)

    semantic_pruning(question, knowledge_sequence, clean_rel_map, topk=30)

    kg_triplets = nebula_db.kg_seqs_to_triplets(knowledge_sequence)
    semantic_pruning_triplets(question, kg_triplets, topk=30)


def test_semantic_pruning_cache(nebula_db: NebulaDB):

    # q1_entity = ['United states', 'States', 'Persona', 'Leisure', 'Leisure time', 'Earnings', 'You', 'Avatar', 'U', 'Profits', 'Debut', 'U.s.', 'United', 'Time', 'Weekend', 'Introduction']

    # q1_entity = ['Ending', 'Last', 'Season', 'Season finale', 'The endgame', 'Last episode', 'Tv', 'Final', 'Final installment', 'Endgame', 'Episode', 'Closing', 'Installment', 'Show', 'Conclusion', 'Finale', 'Last chapter', 'Genre', 'Culmination.', 'Climax', 'Chapter', 'Tv show']

    q1_entity = [
        "Shou zi chew",
        "Ceo",
        "Congressional",
        "Chew",
        "Zi",
        "Hearing",
        "Shou",
        "Congressional hearing",
        "Tiktok",
    ]

    q1_entity = [
        "Children's information",
        "Fine",
        "Kids' information",
        "Kids",
        "Content",
        "Children",
        "Meta",
        "Children's content",
        "Social media safety",
        "Online",
        "Minors' safeguard",
        "Youngsters",
        "Youngsters' details",
        "Online security",
        "Information",
        "Safeguard",
        "Safety",
        "Minors",
        "Details",
        "Media",
        "Instagram",
        "Social",
        "Security",
    ]

    # question = "Who were the top two contestants in the America's Got Talent Season 17 finale?"

    rel_map = nebula_db.get_rel_map(q1_entity, limit=3000)

    clean_rel_map = nebula_db.clean_rel_map(rel_map)
    knowledge_sequence = nebula_db.get_knowledge_sequence(clean_rel_map)

    for kg in knowledge_sequence:
        print(kg)

    print()

    kg_triplets = nebula_db.kg_seqs_to_triplets(knowledge_sequence)

    for kg in kg_triplets:
        print(kg)

    kg_triplets = [" ".join(triplet) for triplet in kg_triplets]
    kg_triplets = [
        triplet for triplet in kg_triplets if triplet in nebula_db.triplet2id
    ]

    for triplet in kg_triplets:
        if triplet not in nebula_db.triplet2id:
            print(triplet)
        # assert triplet in nebula_db.triplet2id, triplet

    embedding_idxs = [nebula_db.triplet2id[triplet] for triplet in kg_triplets]
    embeddings = nebula_db.triplet_embeddings[embedding_idxs]

    print(len(embedding_idxs), embeddings.shape)

    exit(0)


def test_ppr(db: NebulaDB):
    entities = ["Twitter", "Elon musk"]
    question = "What relation between Twitter and Elon musk"
    # rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30000)
    clean_map = db.clean_rel_map(rel_map)
    print_text(f"\nclean_map: {clean_map}\n", color="yellow")

    all_rels = []
    for rels in clean_map.values():
        all_rels += rels
    print("relations:", len(all_rels))

    triplets, rel_to_entities = db.two_hop_parse_multi_triplets(all_rels)

    filter_rels, filter_triplets = filter_pr_rels(
        question, entities, triplets, rel_to_entities, max_ent=5
    )

    # for rel in filter_rels:
    #     print(rel)
    # print('filter_rels', len(filter_rels))

    # for rel in filter_triplets:
    #     print(rel)
    # print('filter_triplets', len(filter_triplets))

    return filter_rels, filter_triplets


def test_query_time(nebula_db: NebulaDB):

    #     ret = nebula_db.execute("""
    # # MATCH (talent:entity {name: 'Talent'})-[:relationship*2]-(neighbor)
    # # RETURN DISTINCT neighbor
    # # LIMIT 30

    # MATCH (sub:entity {name: 'Talent'})-[r*1..2]-(neighbor)
    # RETURN DISTINCT r
    # LIMIT 30
    #                             """)
    #     print(ret)
    # q1 = "Which company won Yahoo Finance's 2022 'Company of the Year' Award?"
    # q1_entity = [
    #     'Honoree', 'Yahoo', 'Award', 'Year', 'Recognition', 'Google',
    #     'Organization', 'Company', 'Company of the Year Award', 'Finance',
    #     'Yahoo Finance', 'Financial', '2022', 'Winner', 'Award Winner'
    # ]

    q1_entity = [
        "Top two contestants",
        "Finale",
        "America's Got Talent",
        "Talent",
        "Top",
        "Contestants",
        "Season 17",
    ]
    q1_entity = [
        "Top two contestants",
        "Finale",
        "America's Got Talent",
        "Top",
        "Contestants",
        "Season 17",
        "Talent",
    ]
    query_time(nebula_db, [q1_entity], limit=30)

    # q2 = "How much did Elon Musk bought Twitter?"
    # q2_entity = [
    #     'Twitter', 'Musk', 'Elon', 'Acquisition', 'media', 'expense',
    #     'platform', 'financial', 'tech giant', 'Elon Musk',
    #     'Social media platform', 'Purchase', 'buyout', 'Social', 'transaction',
    #     'entrepreneur', 'financial transaction', 'tech', 'giant', 'Cost'
    # ]
    # query_time(nebula_db, [q2_entity], limit=30)


def query_time(
    nebula_db: NebulaDB,
    entities,
    limit=30,
):
    # all_time = []
    for en in entities:
        # start_time = time.time()
        rel_map = nebula_db.get_rel_map(en, limit=limit)
        for k, v in rel_map.items():
            print("############", k)
            for rel in v:
                print(rel)
        print()

        clean_rel_map = nebula_db.clean_rel_map(rel_map)
        # print(clean_rel_map)

        for k, v in clean_rel_map.items():
            print("############", k)
            for rel in v:
                print(rel)

        # knowledge = nebula_db.clean_kg_sequences()
        # end_time = time.time()
        # all_time.append(end_time - start_time)
        # print(f'{en} rel_map:', ret)
        # print(len(ret.keys()), len(ret.values()[0]))
        # print(f"{en} cost {end_time-start_time:.3f}")

    # print('all query time: ', [f'{x:.2f}' for x in all_time])
    # print('avg:', np.average(all_time))
    # print('sum:', np.sum(all_time))


def clean_sequence(
    sequence,
    name_pattern=r"(?<=\{name: )([^{}]+)(?=\})",
    edge_pattern=r"(?<=\{relationship: )([^{}]+)(?=\})",
):
    """
    kg result: 'James{name: James} -[relationship:{relationship: Joined}]-> Michael jordan{name: Michael jordan}'

    clean the kg result above to James -Joined-> Michael jordan
    """
    names = re.findall(name_pattern, sequence)
    edges = re.findall(edge_pattern, sequence)
    for name in names:
        print(name)
    assert len(names) == sequence.count("{name:"), sequence
    assert len(edges) == sequence.count("{relationship:")
    for name in names:
        sequence = sequence.replace(f"{{name: {name}}}", "")
    for edge in edges:
        sequence = sequence.replace(
            f"[relationship:{{relationship: {edge}}}]", f"{edge}"
        )
    return sequence


def test_clean_sequence():
    seq = "AssertionError: Apple{name: Apple} -[relationship:{relationship: Committed_to}]-> Diversity and inclusion{name: Diversity and inclusion} <-[relationship:{relationship: Part_of}]- {dis}ability in ai{name: {dis}ability in ai}"
    clened_seq = clean_sequence(seq)

    print(seq)
    print()
    print(clened_seq)


def test_triplets_diff(db="rgb"):

    # load triplet from graph database
    client = NebulaClient()
    client.save_triplets(db, f"./triplets/{db}_db.json")

    all_triplets = read_json(f"/home/yuanh/rag-cache/data/triplets/{db}_triplets.json")
    triplets_db = read_json(f"./triplets/{db}_db.json")

    all_triplets = set([tuple(x) for x in all_triplets])
    triplets_db = set([tuple(x) for x in triplets_db])

    for triplet in all_triplets - triplets_db:
        print(triplet)

    print(len(all_triplets))
    print(len(triplets_db))

    # space_name = 'musique'
    # db = NebulaDB(space_name)
    # db.upsert_triplet(
    #     ('Patricia "pat" bonham', 'Is_parent_of', 'Jason john bonham'))


if __name__ == "__main__":

    from database.nebulagraph import NebulaClient

    space_name = "rgb"
    space_name = "test"
    client = NebulaClient()
    client.show_space()
    client.info(space_name)
    client.count_edges(space_name)
    client.show_edges(space_name, 5)

    space_name = "test"
    space_name = "rgb"
    db = NebulaDB(space_name)
    db.show_space()
    # db.show_edges()
    db.info()
    db.count_edges()
    ret = db.show_space()

    # test_parse_2_hop_rel(db)
    # test_rel_map(db)
    # test_clean(db)
    # test_build_nodes(db)
    # test_save_triplets(db)
    # test_generate_embedding_for_triplets(db)
    # test_query_time(db)
    # test_ppr(db)
    # test_semantic_pruning(db)
    # test_semantic_pruning_cache(db)
    # db.all_entities()
    # test_clean_sequence()
    # test_triplets_diff(db='musique')
