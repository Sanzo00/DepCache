# SFTDataInstance = TypedDict(
#     "SFTDataInstance", {
#         "prompt": str,
#         "question": str,
#         "answers": List[str],
#         "generated": str,
#         "inputs": SFTDataInstanceInputs,
#         "documents": List[Document]
#     })


from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, AutoModel


from transformers.models.llama.modeling_llama import (
    # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM)
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    AutoModelForCausalLM,
    #   PreTrainedModel,
    GenerationConfig,
    # set_seed,
    # AutoConfig
)



def tokenizer_instance():
    system_prompt = "You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference documents that may help you in answering the user's question.\n\n"
    for d_idx in range(0, 3):
        # doc = ins["documents"][d_idx]
        # system_prompt += f"- Title: {doc['title']}\n{doc['text'].strip()}\n"
        system_prompt += f"- Title: TTTTTTTTTTT{d_idx}\nDDDDDDDDDDDDDDDDDDDDDDDDDDDDD{d_idx}\n"

    system_prompt = system_prompt.strip()

    user_prompt = f"Please write a high-quantify answer for the given question using only the provided search documents (some of which might be irrelevant).\nQuestion: What is FXXX?".strip(
    )

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path='/home/hdd/model/Mistral-7B-Instruct-v0.3')
        # pretrained_model_name_or_path='/home/hdd/model/Meta-Llama-3-8B-Instruct')


    # 打印特殊符号
    print("Special Tokens:")
    for token_name, token_value in tokenizer.special_tokens_map.items():
        print(f"{token_name}: {token_value}")

    # 打印特殊符号的ID
    print("\nSpecial Tokens IDs:")
    for token_name, token_value in tokenizer.special_tokens_map.items():
        print(f"{token_name}: {tokenizer.convert_tokens_to_ids(token_value)}")



    if tokenizer.special_tokens_map['eos_token'] == '</s>':
        print('mistral')
    elif tokenizer.special_tokens_map['eos_token'] == '<|eot_id|>':
        print('llama')
    



    prompt = tokenizer.apply_chat_template(
        conversation=[
          
            
        {
            "role": "system",
            "content": system_prompt
        }, 
          {
            "role": "user",
            "content": user_prompt
        },

        # {
        #     "role": "assistant",
        #     "content": user_prompt
        # },
        
        
        
        
        ],
        tokenize=False,
        add_generation_prompt=True)
    # ins["prompt"] = prompt.replace(
    #     "<|eot_id|><|start_header_id|>user<|end_header_id|>",
    #     "\n<|eot_id|><|start_header_id|>user<|end_header_id|>")
    print(prompt)

    # prompt += 'xxx</s>'
    # print(prompt)
    # import torch

    # inputs_ids = tokenizer.encode(prompt, add_special_tokens=True)
    # inputs_ids = torch.tensor(inputs_ids, device='cuda:1')

    # model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
    #     pretrained_model_name_or_path='/home/hdd/model/Mistral-7B-Instruct-v0.3',
    #     torch_dtype=torch.bfloat16,
    #     # device_map=f"cuda:{device}",
    #     attn_implementation="sdpa").to("cuda:1")
    

    # outputs = model.generate(
    #     input_ids=inputs_ids,
    #     # generation_config=generation_config,
    #     # use_cache=True,
    #     eos_token_id=[tokenizer.eos_token_id],
    #     tokenizer=tokenizer
    # )
    # output_text = tokenizer.decode(token_ids=outputs[0].tolist())
    
    # print(outputs[0])
    # print(output_text)


    # attn_implementation="flash_attention_2")
    # model.eval()

    # print(inputs_ids)


tokenizer_instance()