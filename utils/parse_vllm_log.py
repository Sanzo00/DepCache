import re
import json
from manage.test import (
    encode,
    decode,
    get_reuse_token_range,
    # , get_kg_sequences
)


def extract_input_sequences(log_file):
    with open(log_file, 'r', encoding='utf-8') as file:
        log_content = file.read()

    # 使用正则表达式匹配输入序列
    pattern = r'#############prompt:(.*?)################'
    input_sequences = re.findall(pattern, log_content, re.DOTALL)

    # 去掉匹配结果中的多余空格和换行符
    input_sequences = [seq.strip() for seq in input_sequences]

    return input_sequences


def parse_prompts(log_file):

    keywords_input = []
    synomys_input = []
    qa_input = []

    input_sequences = extract_input_sequences(log_file)
    for i, seq in enumerate(input_sequences):
        # print(f"输入序列 {i+1}:\n{seq}\n")
        if 'Generate synonyms' in seq:
            synomys_input.append(seq)
        elif '5 keywords' in seq:
            keywords_input.append(seq)
        elif 'knowledge sequence in max' in seq:
            qa_input.append(seq)
        else:
            print(seq)
            continue

    print(
        f"keyword {len(keywords_input)}, synomys {len(synomys_input)}, qa {len(qa_input)}"
    )

    return keywords_input, synomys_input, qa_input


log_file = 'vllm.log'

keywords_input, synomys_input, qa_input = parse_prompts(log_file)

first_qa = qa_input[0]
second_qa = qa_input[1]
print(first_qa)
print()
# print(second_qa)


def find_pos(seq, target, next=False):
    assert target in seq
    pos = seq.find(target)
    if next:
        pos += len(target)
    return pos


system_prompt = 'Context information is below.\n---------------------\nThe following are knowledge sequence in max depth 2 in the form of directed graph like:\n`subject -[predicate]->, object, <-[predicate_next_hop]-, object_next_hop ...` extracted based on key entities as subject:\n'

prompt_metas = []

for one_qa in qa_input:
    start = find_pos(one_qa, system_prompt, next=True)
    end = find_pos(one_qa, '---------------------\nGive', next=False)

    kg_seqs = one_qa[start:end].strip().split('\n')

    last_prompt = one_qa[end:]
    kg_seqs_comma = ', '.join(kg_seqs)
    prompt = f'{system_prompt} {kg_seqs_comma}, \n{last_prompt}'

    print(len(kg_seqs))
    reuse_seqs = [seq + ',' for seq in kg_seqs]

    system_prompt_token = encode(system_prompt)
    system_prompt_token_offset = (0, len(system_prompt_token))

    reuse_seq_token_offset = [system_prompt_token_offset
                              ] + get_reuse_token_range(prompt=prompt,
                                                        reuse_seqs=reuse_seqs,
                                                        verbose=False)

    reuse_seqs = [system_prompt] + reuse_seqs
    print(reuse_seqs)
    print(len(reuse_seqs))

    en_prompt = encode(prompt)
    for seq, offset in zip(reuse_seqs, reuse_seq_token_offset):
        en_seq = encode(seq)
        off_seq = en_prompt[offset[0]:offset[0] + offset[1]]
        # print(offset)

        if 'Context information' in seq:
            assert en_seq == off_seq
        else:
            assert en_seq[1:] == off_seq, f'{en_seq}\n{off_seq}'

        if 'Context information' in seq:
            assert seq == decode(off_seq)[4:], f"{seq}\n{decode(off_seq)}"
        else:
            assert seq == decode(off_seq), f"{seq}\n{decode(off_seq)}"

    one_meta = {
        'prompt': prompt,
        'kg_seqs': reuse_seqs,
        'kg_seq_token_offset': reuse_seq_token_offset,
    }
    prompt_metas.append(one_meta)

out_file = 'vllm_prompts.json'

with open(out_file, 'w') as f:
    json.dump(prompt_metas, f, indent=2)

print(f'save to {out_file}')
