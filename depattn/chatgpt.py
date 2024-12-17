import json
import openai
from utils import file_exist
from llama_index.core.utils import print_text


class ChatGPT:

    def __init__(self, config_path="openai_config.json"):
        assert file_exist(config_path)
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self.api_key = self.config.get("api_key")
        self.base_url = self.config.get("base_url",
                                        "https://api.openai.com/v1")
        self.model = self.config.get("model", "gpt-3.5-turbo")

        print_text(f"chatgpt model {self.model}\n", color='red')

        openai.api_key = self.api_key
        openai.base_url = self.base_url
        self.client = openai

    def chat(self, prompt, temperature=0):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": prompt
                }],
                temperature=temperature)
            response = response.choices[0].message.content
            return response.strip()
        except Exception as e:
            print(f"Error in OpenAI API call: {e}")
            return None


if __name__ == '__main__':
    gpt = ChatGPT()

    prompt = 'hello, who are you?'
    response = gpt.chat(prompt)

    print_text(f'{prompt}\n', color='yellow')
    print_text(f'{response}\n', color='green')
