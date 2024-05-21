from transformers import pipeline
from llama_index.core.utils import print_text

model_name = {'rebel': "Babelscape/rebel-large"}


class TripletExtractor:

    def __init__(self, model='rebel', device="cuda:0", verbose=False):
        self.triplet_extractor = pipeline(
            "text2text-generation",
            model=model_name[model],
            tokenizer=model_name[model],
            device=device,
        )
        self.verbose = verbose

    def extract_triplets(self, input_text):
        print('input_text', len(input_text))
        if self.verbose:
            print_text(f'input_text:\n{input_text}\n', color='yellow')

        text = self.triplet_extractor.tokenizer.batch_decode([
            self.triplet_extractor(input_text,
                                   return_tensors=True,
                                   return_text=False)[0]["generated_token_ids"]
        ])[0]

        triplets = []
        relation, subject, relation, object_ = "", "", "", ""
        text = text.strip()
        current = "x"
        for token in (text.replace("<s>", "").replace("<pad>",
                                                      "").replace("</s>",
                                                                  "").split()):
            if token == "<triplet>":
                current = "t"
                if relation != "":
                    triplets.append(
                        (subject.strip(), relation.strip(), object_.strip()))
                    relation = ""
                subject = ""
            elif token == "<subj>":
                current = "s"
                if relation != "":
                    triplets.append(
                        (subject.strip(), relation.strip(), object_.strip()))
                object_ = ""
            elif token == "<obj>":
                current = "o"
                relation = ""
            else:
                if current == "t":
                    subject += " " + token
                elif current == "s":
                    object_ += " " + token
                elif current == "o":
                    relation += " " + token

        if subject != "" and relation != "" and object_ != "":
            triplets.append(
                (subject.strip(), relation.strip(), object_.strip()))

        return triplets
