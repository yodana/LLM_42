import argparse
import json
from llm_sdk.llm_sdk import Small_LLM_Model
from step_machine import *
import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x))  # Stabilizing to prevent overflow
    return exp_x / np.sum(exp_x)

def state_machine():
    #creation de state machine avec le json functions_definition.json
    return 0

def parse_json_def(file_src):
    f = open(file_src)
    j = f.read()
    return json.loads(j)

def parse_json_prompts(file_src):
    f = open(file_src)
    j = f.read()
    return json.loads(j)



def get_vocjson_to_list(file_src):
    with open(file_src, mode='r') as f:
        json_data = json.load(f)
        list_data = []
        for j_dict in json_data:
            list_data.append(j_dict)
    return list_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
                    prog='LLM_42',
                    description='A constrained decoding for JSON'
                    )
    parser.add_argument('-m')
    args = parser.parse_args()
    dict_prompts = parse_json_prompts(args.m + "/data/input/function_calling_tests.json")
    dict_def = parse_json_def(args.m + "/data/input/functions_definitions.json")
    prompts = []
    for k in dict_prompts:
        for key,value in k.items():
            prompts.append(value)
    print(prompts)
    model = Small_LLM_Model(device="cpu")
    for p in prompts:
        input_text = p
        encode_text = model.encode(input_text).tolist()[0]
        #print(encode_text)
        print(len(model.get_logits_from_input_ids(encode_text)))
        soft = softmax(model.get_logits_from_input_ids(encode_text)).tolist()
        soft_index = soft.index(max(soft))
        voc_json = get_vocjson_to_list(model.get_path_to_vocab_file())
        print(voc_json[soft_index])
        #print(model.get_path_to_tokenizer_file())
        
        '''inputs = model._tokenizer(input_text, return_tensors="pt")
        get_logits_from_input_ids(inputs.tokens)
        print(inputs)
        outputs = model._model.generate(**inputs)
        #print(outputs[0])
        generated_text = model.decode(outputs[0])
        #print(generated_text)'''

    
