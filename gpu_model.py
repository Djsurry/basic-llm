import math
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset

# uv run --with torch --with transformers --with datasets gpu_model.py  
# background
#  caffeinate -s nohup uv run --with torch --with transformers --with datasets gpumodel.py > train.log 2>&1 &


# Device
device = 'cpu'
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Hyperparameters
d_model = 384
n_heads = 6
d_head = d_model // n_heads
n_layers = 6
d_ff = 1536
e = 1e-4
context_length = 256
dropout_rate = 0.1
batch_size = 8
learning_rate = 3e-4
epochs = 1
ninf = float('-inf')

# Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
vocab_size = tokenizer.vocab_size

# First define training matrices, use requires_grad over Parameter to avoid pytorch higher level stuff

# use Xavier initialization, divide matrices by 1/sqrt(key), where key is the rows in the second arg of matmul (fan in)
def xavier(tensor, scale):
    # have to do the .data here to keep it a leaf tensor (Created by me an thus eligible for autograd)
    tensor.data = tensor.data * (1 / math.sqrt(scale))
    return tensor 

# Globals first
TOKEN_EMBEDDING = torch.randn(vocab_size, d_model, requires_grad=True, device=device)  # meaning embeddings
POS_EMBEDDING = torch.randn(context_length, d_model, requires_grad=True, device=device) # 1 vector for each position
OUTPUT_PROJ = xavier(torch.randn(d_model, vocab_size, requires_grad=True, device=device), d_model)
final_gamma = torch.ones(d_model, requires_grad=True, device=device) # init as ones so LayerNorm starts as literally just normalize to mean 0 var 1
final_beta = torch.zeros(d_model, requires_grad=True, device=device) # init as zeros so LayerNorm starts as literally just normalize to mean 0 var 1

# attention, each is one d_model by d_head matrix per layer per head
W_Q = xavier(torch.randn(n_layers, n_heads, d_model, d_head, requires_grad=True, device=device), d_model) # projection
W_K = xavier(torch.randn(n_layers, n_heads,d_model, d_head, requires_grad=True, device=device), d_model) # key projection
W_V = xavier(torch.randn(n_layers, n_heads, d_model, d_head, requires_grad=True, device=device), d_model) # value projection
W_O = xavier(torch.randn(n_layers, d_model, d_model, requires_grad=True, device=device), d_model) # output projection (combines heads abck to models)
att_gamma = torch.ones(n_layers, d_model, requires_grad=True, device=device) # init as ones so LayerNorm starts as literally just normalize to mean 0 var 1
att_beta = torch.zeros(n_layers, d_model, requires_grad=True, device=device) # init as zeros so LayerNorm starts as literally just normalize to mean 0 var 1


# feed forward
W_1 = xavier(torch.randn(n_layers, d_model, d_ff, requires_grad=True, device=device), d_model) # expands the input to ff size
b_1 = torch.zeros(n_layers, d_ff, requires_grad=True, device=device) # bias vector, start as zeros cuz additive
W_2 = xavier(torch.randn(n_layers, d_ff, d_model, requires_grad=True, device=device), d_ff) # ff size back to model
b_2 = torch.zeros(n_layers, d_model, requires_grad=True, device=device) # bias vector, start as zeros cuz additive
ff_gamma = torch.ones( n_layers, d_model, requires_grad=True, device=device) # init as ones so LayerNorm starts as literally just normalize to mean 0 var 1
ff_beta = torch.zeros(n_layers, d_model, requires_grad=True, device=device) # init as zeros so LayerNorm starts as literally just normalize to mean 0 var 1

params = [TOKEN_EMBEDDING,POS_EMBEDDING,OUTPUT_PROJ,final_gamma,final_beta,W_Q,W_K,W_V,W_O,att_gamma,att_beta,W_1,b_1,W_2,b_2,ff_gamma,ff_beta]




# one single attention step per head cuz its easier for me to conceptualize, tokens are context_length x d_model
def attention(tokens, head, layer, padding_mask=None):
    # if batch is true, tokens tensor has an extra dimension (batch_idx, ctx, model)
    # @ operator does distributed matmul by default, so everything still works except the masking
    if padding_mask is None:
        input_size = tokens.size()[0]
    else:
        input_size = context_length
     
    # we do the thing. First get Q, K, V
    # (input_size, d_model) @ (d_model, d_head) = (input_size, d_head)
    Q =  tokens @ W_Q[layer][head]
    K =  tokens @ W_K[layer][head]
    V =  tokens @ W_V[layer][head]
    # those three are now (input_size, d_head)

    # then do formula softmax(QK^T/sqrt(d_head) + M) V
    # Q @ K.T => (input_size, d_head) @ (d_head, input_size) = (input_size, input_size)
    # crucially, this is not neccasarily the full context

    if padding_mask is None:
        # previously upper_triangle
        to_mask = torch.triu(torch.ones(input_size, input_size, device=device), diagonal=1).bool()
    else:
        # we want the upper triangle PER batch_idx, not sure if negative one is right but last dim
        upper_triangles = torch.triu(torch.ones(batch_size, input_size, input_size, device=device), diagonal=1).bool()
        # we also need to mask padding tokens (use unsqueeze to add a query dimension to make it (batch_size, ctx, ctx) as required
        # can just add the masks element wise, have to bool cuz some might be 2 now
        to_mask = (upper_triangles + padding_mask.unsqueeze(1)).bool()


    # Fill in the upper triangle, past tokens not allowed to attend to future tokens (attends to here means "reads from")
    if padding_mask is None:
        toSoftMax = ((Q @ K.T) / math.sqrt(d_head)).masked_fill(to_mask, ninf)
    else:
        # since its a 3d tensor here, have to only swap last 2 dimensions
        toSoftMax = ((Q @ K.transpose(-2, -1)) / math.sqrt(d_head)).masked_fill(to_mask, ninf)
    
    # softmax along rows
    softMaxxed = F.softmax(toSoftMax, -1) # -1 for last dimension (the key). just 1 cuz 2D but better for batching later

    return softMaxxed @ V # returns (input_size, d_head)


# just exapnd to ff size, and compress
# token here is (context_length, d_model)
def ff(tokens, layer):
    # formula here G(R)ELU(x @ W_1 + b_1) @ W_2 + b_2 
    # get bigger
    # b_1 vector applied to each row in tokens @ W_1
    tokens_ff = tokens @ W_1[layer] + b_1[layer] # (context_length, d_ff)
    activated = F.gelu(tokens_ff)

    # (ctx, dff) @ (dff, d_model) = (ctx, dmodel)
    return activated @ W_2[layer] + b_2[layer]  # returns (context_length, d_model)

# LayerNorm(x) = γ * (x - mean) / sqrt(variance + ε) + β
def LayerNorm(x, g, b):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True)
    return g * (x - mean) / torch.sqrt(var + e) + b


# tokens (token_size, d_model), n is layer number
def run_layer(tokens, n, padding_mask=None):
    training = padding_mask is not None
    # layernorm first
    normed = LayerNorm(tokens, att_gamma[n], att_beta[n])
  
    # for every head, run attention
    head_outputs = [attention(normed, i, n, padding_mask) for i in range(n_heads)]
    att_results = torch.cat(head_outputs, dim=-1)  # (ctx, d_model)

    # att_reuslts is now (ctx, d_model) properly
    # now  use  W_O
    mixed = att_results @ W_O[n] # (ctx, d_model)

    # apply dropout for training
    if (training):
        # dropout rate literally means just make dropout_rate% of values 0
        # this mask is a tensor of the same shape, with dropout_rate% of the values 0 and all other
        # being scaled by  (1 / (1 - dropout_rate) in order to keep magnitudes consistent
        mask = (torch.rand_like(mixed) > dropout_rate) * (1 / (1 - dropout_rate))
        # importantly, not matmul. Apply mask element wise
        mixed = mixed * mask



    # add back og input to each row
    combined = mixed + tokens # pytorch does this nicely for me

    # now ff
    normed2 = LayerNorm(combined, ff_gamma[n], ff_beta[n])
    fed_forward = ff(normed2, n)

    # apply dropout here too
    if (training):
        mask = (torch.rand_like(fed_forward) > dropout_rate) * (1 / (1 - dropout_rate))
        fed_forward = fed_forward * mask


    # finally another residual
    return fed_forward + combined

def tokenize(text):
    # we get a list of ids from the tokenizer, it already knows how to break a string into tokens
    ids = tokenizer.encode(text)
    # we get the meaning from our learned matrix
    meaning = TOKEN_EMBEDDING[ids]
    # encode positional information
    positional = POS_EMBEDDING[:len(ids)]
    # final token is combination of meaning + position
    return meaning + positional

def training_inference(tokens, padding_mask):
    for layer in range(n_layers):
        tokens = run_layer(tokens, layer, padding_mask)

    # final layernorm
    tokens = LayerNorm(tokens, final_gamma, final_beta)

    # return log_softmaxxed logits for all positions for training
    return [F.log_softmax(n @ OUTPUT_PROJ, dim=-1) for n in tokens]



def inference(prompt, temp):
    # First step is to tokenize
    tokens = tokenize(prompt)
    if len(tokens) > context_length:
        return { "status": "failed", "reason": "context_limit_exceeded" }

    # run layers
    for layer in range(n_layers):
        tokens = run_layer(tokens, layer, None)

    # final layernorm
    tokens = LayerNorm(tokens, final_gamma, final_beta)


    result = tokens[-1]

    # map back to vocob
    logits = result @ OUTPUT_PROJ
    

    if (temp != 0):
        # temp
        scaled_logits = logits / temp
        probs = F.softmax(scaled_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
    else:
        # greedily grab most likely token, sample at some point
        probs = F.softmax(logits, dim=-1)
        next_token = torch.argmax(probs)

    return tokenizer.decode(next_token)


def cross_entropy_loss(inferred,x, i):
    # at point i in the training data x, inferred[i] target is i+1 in x because it predicts the next token
    idx = tokenizer.encode(x)[i + 1]
    # get the correct row in inferred via the position we are looking at
    prob = inferred[i][idx]
    # this used to be return -torch.log(prob + 1e-9) # avoid inf
    # but now that we are using log_softmax in training return, no need. log_softmax is more numerically stable for small values
    return -1 * prob

# weight = weight - learning_rate * weight.grad 
def sgd(param):
    param.data = param.data - learning_rate * param.grad


adam_averages = {}
adam_b_mom = 0.9
adam_b_gradsqr = 0.999

def update_moving_average(avg, new_value, b):
    return b * avg + ( 1 - b ) * new_value


def adam(param):
    if id(param) not in adam_averages.keys():
        adam_averages[id(param)] = { "momentum": torch.zeros_like(param), "squared_grad": torch.zeros_like(param), "count": 0}

    # update
    averages = adam_averages[id(param)]
    averages["count"] += 1
    averages["momentum"] = update_moving_average(averages["momentum"], param.grad, adam_b_mom)
    averages["squared_grad"] = update_moving_average(averages["squared_grad"], (param.grad ) ** 2, adam_b_gradsqr)

    # momentum on top defines "average direction", normalize with the squared_grad
    # also want to normalize based on count and beta, so that the empty data (tensors initialized to zeros) doesnt drown out the actual data. actual data is always off by a factor of (1-b^t)
    # example. At step 1, momentum = 0.1 * grad, we only care about grad so its supressed by a factor 0.1 (1-b). at teo 2 momentum = 0.9 * (0.1 * grad1) + 0.1 * grad2 = 0.09 * grad1 + 0.1 * grad2. The total weight on actual data is 0.19, which is (1 - 0.9^2) = (1 - β^2)
    direction_tensor = (averages["momentum"] / (1 - adam_b_mom ** averages["count"])) / (torch.sqrt(averages["squared_grad"] / (1 - adam_b_gradsqr ** averages["count"])) + 1e-8) # epsilon for divison by 0 error

    # now apply smooth
    param.data = param.data - learning_rate * direction_tensor
      
    
def train_in_batches(batch):
    # stories here is a batch_size array. Need to construct a (stories, ctx, d_model) tensor
    # for tokens, which nicely feeds through run_layer
    tokens = torch.zeros(batch_size, context_length, d_model, device=device)
    padding_mask = []
    
    data_idx = 0
    for data in batch:
        data_tokens = tokenize(data)
        size = len(data_tokens)
        padding = torch.ones(context_length - size, d_model, device=device)
        padded_tokens = torch.cat([data_tokens, padding], dim=0)
        
        # padding vector mask here is now a boolean vector where the 1s are the padding and 0 is real data
        padding_mask.append(torch.cat([torch.zeros(size, device=device), torch.ones(context_length - size, device=device)]))
        tokens[data_idx] = padded_tokens
        data_idx += 1

    # padding_makse is now of size (batch_size, context_length)
    padding_mask = torch.stack(padding_mask, dim=0)

    inferred = training_inference(tokens, padding_mask)

    errors = []
    for i in range(batch_size): 
        # since inferred is softmax logits, it is a vector with an elem per word in vocab, and a number (-inf,0] specifying models confidence its the next token, (not 0,1 anymore because we are using log_softtmax over softmax)
        # for error, we can just do "how close is this to one". its nice to instead to -log(prob), because then we get a nice [0,inf] bounds that punishes the
        # model extra for being very bad. this is cross-entropy loss
        # batchmed mode, so need to go batch by batch
        for j in range(len(inferred[i])-1):
            # stop when we get to the padding boundary
            if padding_mask[i][j+1]:
                break
            errors.append(cross_entropy_loss(inferred[i],batch[i],j))

    

    # average out the erorrs
    error = sum(errors) / len(errors)
    print("Error: " + str(error))
    # run backprop, pytorch does this for me thats why we need to keep computation graph in place
    error.backward()

    for param in params:
        adam(param)
        # reset param.grad because pytorch accumulates
        param.grad.zero_()




def train(x, batch_idx):
    # first run model 
    inferred = inference(x, 0, True)

    # we can train on all substrings
    training_passes = len(inferred)-1
    errors = []
    for i in range(training_passes): 
        # since inferred is softmax logits, it is a vector with an elem per word in vocab, and a number (-inf,0] specifying models confidence its the next token, (not 0,1 anymore because we are using log_softtmax over softmax)
        # for error, we can just do "how close is this to one". its nice to instead to -log(prob), because then we get a nice [0,inf] bounds that punishes the
        # model extra for being very bad. this is cross-entropy loss
        errors.append(cross_entropy_loss(inferred,x,i))

    

    # average out the erorrs
    error = sum(errors) / training_passes
    print("Error: " + str(error))
    # run backprop, pytorch does this for me thats why we need to keep computation graph in place
    error.backward()

    # apply grad if we are finished a batch
    if batch_idx % batch_size == 0:
        print("Updating weights!")
        for param in params:
            adam(param)
            # reset param.grad because pytorch accumulates
            param.grad.zero_()



def run_model(prompt):
    output = ''
    while len(tokenizer.encode(prompt + output)) < context_length:
        next_token = inference(prompt + output, 0.8)
        if next_token == tokenizer.eos_token:
            break

        output += next_token

    return output

def run_training(dataset, split, skip = False):
    print("Loading dataset...")
    dataset = load_dataset(dataset, split=f'train[:{split}]')
    idx = 0
    if skip:
        dataset = dataset.select(range(skip, len(dataset)))
        idx = skip

    print("Starting training...")
    batch = []
    for datapoint in dataset:
        training_data = datapoint['text'] + tokenizer.eos_token;
        tokens = tokenizer.encode(training_data)
        if len(tokens) > context_length:
            # i think just skip these
            print("Finished " + str(idx + 1) + " out of " + str(len(dataset)))
            if idx % (100*batch_size)== 0:
                save(idx)
            idx += 1
            continue
            # training_data = tokenizer.decode(tokens[:context_length])

        batch.append(training_data)
        if len(batch) == batch_size:
            print("Training batch")
            train_in_batches(batch)
            batch = []
        

        idx += 1
        print("Finished " + str(idx + 1) + " out of " + str(len(dataset)))
        if idx % (100*batch_size)== 0:
            save(idx)


def save(i):
    torch.save([p.data for p in params], f'checkpoint{i}_adam.pt')
    ordered_adam_averages = {}
    for j in range(len(params)):
        ordered_adam_averages[j] = adam_averages[id(params[j])]

    torch.save(ordered_adam_averages, f'checkpoint{i}_adam_averages.pt')




def load(i):
    saved = torch.load(f'checkpoint{i}_adam.pt', map_location=device)
    for param, saved_data in zip(params, saved):
        param.data = saved_data
    ordered_adam_averages = torch.load(f'checkpoint{i}_adam_averages.pt', map_location=device)

    for j in range(len(params)):
        adam_averages[id(params[j])] = ordered_adam_averages[j]



def train_from_checkpoint(i):
    load(i)
    run_training('roneneldan/TinyStories', 1000001, i)
    save("final")



def run_from_checkpoint(i):
    load(i)
    while True:
        inp = input("=> ")
        if inp == 'q':
            break
        print(run_model(inp))


run_from_checkpoint(99200)
