from llm_sdk.llm_sdk import Small_LLM_Model
import json

def main(int) -> str:
    return f'Hello World'

model = Small_LLM_Model(device="cpu")

import torch
input_text = "What is the sum of 40 and 2?"
inputs = model._tokenizer(input_text, return_tensors="pt")
print(inputs)
outputs = model._model.generate(**inputs)
print(outputs[0])
generated_text = model.decode(outputs[0])
print(generated_text)

#print(model.decode(predictions))

'''test_encode = model.encode("SALUT")
print(test_encode)
r = model.get_path_to_vocab_file()
t = model.get_path_to_tokenizer_file()
reponse_logits = model.get_logits_from_input_ids([  50,  969, 1381])
print(len(model.get_logits_from_input_ids([  50,  969, 1381])))
print(t)
j = 0
for r in reponse_logits:
    if r > 10:
        print(r)   
        print(j)
    j = j + 1'''

'''with open(r) as f:
    data = json.load(f)


j = 0
for i in data:   
    if reponse_logits[j] > 10:
        reponse_logits[j]
        print(i)
    j = j + 1'''

#print(model.encode("SALUT"))
#reponse_ids = model.get_logits_from_input_ids()
#print(reponse_ids)
