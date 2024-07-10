from vllm import LLM, SamplingParams
import os
import logging
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARN)

# Initialize the tokenizer
# model_name = "bert-base-uncased"
model_name = '/home/hdd/model/llama2-7b-hf'
tokenizer = AutoTokenizer.from_pretrained(model_name)


def encode_decode(text):
    print('\n#################')
    print(f'Input Text: {text!r}', )
    encoded_text = tokenizer.encode(text, add_special_tokens=True)
    print(f"Encoded Text: {encoded_text}")

    # Decode the encoded text
    decoded_text = tokenizer.decode(encoded_text)
    # print(f"Decoded Text: {decoded_text}")
    print("Decoded Text:", [tokenizer.decode(x) for x in encoded_text])
    print()

    return encoded_text, decoded_text


def encode(text):
    encoded_text = tokenizer.encode(text, add_special_tokens=True)
    return encoded_text


def decode(text):
    decoded_text = tokenizer.decode(text)
    return decoded_text


def find_subsequence(main_list, sub_list):
    sub_len = len(sub_list)
    for i in range(len(main_list) - sub_len + 1):
        if main_list[i:i + sub_len] == sub_list:
            return i
    return -1


def get_kg_sequences(prompt,
                     kg_start_str='Your are QA expert.\n',
                     kg_end_str=' Please answer',
                     verbose=False):

    # get kg prompt
    start = prompt.find(kg_start_str) + len(kg_start_str)
    end = prompt.find(kg_end_str)
    kg_prompt = prompt[start:end].strip()

    if verbose:
        print('kg_prompt:', repr(kg_prompt))

    kg_seqs = [
        seq.strip() + ',' for seq in kg_prompt.split(',') if len(seq) > 0
    ]

    if verbose:
        print(kg_seqs)

    return kg_seqs


def get_reuse_token_range(prompt, reuse_seqs, verbose=False):

    prompt_token = encode(prompt)
    reuse_seq_tokens = [encode(seq) for seq in reuse_seqs]

    if verbose:
        print('prompt_token', prompt_token)
        print('reuse_seq_tokens', reuse_seq_tokens)

    reuse_seq_token_offset = []
    for i, reuse_tokens in enumerate(reuse_seq_tokens):
        pos = find_subsequence(prompt_token, reuse_tokens[1:])
        assert pos > -1, f"pos = {pos}"
        if verbose:
            print(pos, len(reuse_tokens), reuse_tokens)
        # reuse_seq_token_offset.append((i, pos, len(reuse_tokens) - 1))
        reuse_seq_token_offset.append((pos, len(reuse_tokens) - 1))

    return reuse_seq_token_offset


system_prompt = 'Your are QA expert.\n'
system_prompt_token = encode(system_prompt)
system_prompt_token_offset = (0, len(system_prompt_token))
print(f'system_prompt: {system_prompt!r}')
print(f'{system_prompt_token_offset} {system_prompt_token}')

prompt1 = f'{system_prompt} Taylor <-Interview with her- King, Taylor <-Has title of- King,\n Please answer the question: who is Taylor?'

prompt2 = f'{system_prompt} Taylor <-Has title of- King, Taylor <-Interview with her- King,\n Please answer the question: how old Taylor?'

reuse_sequences1 = get_kg_sequences(prompt=prompt1, verbose=False)
reuse_seq_token_offset1 = [system_prompt_token_offset] + get_reuse_token_range(
    prompt=prompt1, reuse_seqs=reuse_sequences1, verbose=True)
print(f'reuse_sequences1: {reuse_sequences1!r}')
print(f'reuse_seq_token_offset1: {reuse_seq_token_offset1!r}')
print()

reuse_sequences2 = get_kg_sequences(prompt=prompt2, verbose=False)
reuse_seq_token_offset2 = [system_prompt_token_offset] + get_reuse_token_range(
    prompt=prompt2, reuse_seqs=reuse_sequences1, verbose=True)
print(f'reuse_sequences2: {reuse_sequences2!r}')
print(f'reuse_seq_token_offset2: {reuse_seq_token_offset2!r}')

reuse_meta_prompt1 = {
    'kg_seqs': reuse_sequences1,
    'kg_seq_token_offset': reuse_seq_token_offset1,
}

reuse_meta_prompt2 = {
    'kg_seqs': reuse_sequences1,
    'kg_seq_token_offset': reuse_seq_token_offset2,
}

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# model_name = "/home/hdd/model/vicuna-7b-v1.5"
# model_name = "/home/hdd/model/Qwen1.5-0.5B"
model_name = '/home/hdd/model/llama2-7b-hf'

sampling_params = SamplingParams(
    temperature=0,
    top_p=0.95,
    max_tokens=2,
    #  max_query_len=2
)

llm = LLM(
    model=model_name,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.65,
    tokenizer_mode='auto',
    # trust_remote_code=True,
    # enforce_eager=True,
    # use_v2_block_manager=False,
    # enable_prefix_caching=True,
    enable_reuse=True,
    # disable_sliding_window=True,
    # enable_prefix_caching=False
    # max_model_len=100,
    # max_query_len=4,
)


def generate(prompts, reuse_meta, info=""):
    print(f'\n################ generate {info} ################')

    outputs = llm.generate(prompts=prompts,
                           sampling_params=sampling_params,
                           prompt_token_ids=None,
                           reuse_meta=reuse_meta)
    # Print the outputs.
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"\nPrompt: {prompt!r}, Generated text: {generated_text!r}\n")
    print()


generate(prompt1, reuse_meta_prompt1, 'first round')
generate(prompt2, reuse_meta_prompt2, 'second round')
generate(prompt1, reuse_meta_prompt1, 'third round')
