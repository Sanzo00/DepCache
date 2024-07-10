from utils.llm_env import OllamaEnv
from data.rgb_info import get_rgb_instances
import random
import json
from llama_index.core.utils import print_text

if __name__ == '__main__':

    #  llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11434)
    llm_env = OllamaEnv(llm_mode_name='llama2:70b', port=11434)

    rgb_data = '/home/hdd/dataset/kg-data/rgb/en.json'
    generate_rgb_data = '/home/hdd/dataset/kg-data/rgb/en_generate.json'

    rgb_instances = get_rgb_instances(rgb_data)

    select = 30
    random.seed(2000)
    rgb_instances_select = random.sample(rgb_instances, select)

    print(
        f'sample {len(rgb_instances_select)} from rgb instance {len(rgb_instances)}',
    )

    rgb_instances_generate = []
    for instance in rgb_instances_select:
        question = instance['query']
        generate_question = llm_env.generate_same_question(question)
        if not generate_question:
            print_text(f"wrong: {question}\n", 'red')
            continue

        print(
            f'question: {question}\ngenerate_question: {generate_question}\n')

        rgb_instances_generate.append(instance)

        generate_instance = instance.copy()
        generate_instance['query'] = generate_question
        rgb_instances_generate.append(generate_instance)

    print(f'geneare rgb instance {len(rgb_instances_generate)}')
    for instance in rgb_instances_generate:
        print(instance['query'])

    with open(generate_rgb_data, 'w', encoding='utf-8') as file:
        for instance in rgb_instances_generate:
            json.dump(instance, file, ensure_ascii=False)
            file.write('\n')
    print(
        f'save {len(rgb_instances_generate)} instances to {generate_rgb_data}.'
    )
