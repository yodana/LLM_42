

def verif_token_valid(tokens, voc):
    if tokens in voc:
        return True
    return False

def step_begin(tokens):
    voca = "["
    if verif_token_valid(tokens, voca) == True:
        return True
    return False