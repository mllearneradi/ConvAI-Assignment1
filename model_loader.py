
import os, json, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

tokenizer = None
model = None
load_attempted = False



BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = str(
    BASE_DIR / "models" / "Qwen2.5-0.5B-Instruct"
)

def load_local_model():
    print(MODEL_NAME)
    global tokenizer, model, load_attempted
    if load_attempted:
        return
    load_attempted = True
    if os.getenv('GROUP144_DISABLE_LLM', '').lower() in {'1','true','yes'}:
        return
    try:
        local_only = os.getenv('GROUP144_LOCAL_FILES_ONLY', '1') == '1'
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float32, local_files_only=local_only
        )
        model.eval()
    except Exception as e:
        print(e)
        tokenizer = model = None

def generate_response(system_prompt, user_prompt, max_new_tokens=256):
    load_local_model()
    if model is None:
        return None
    import torch
    messages = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors='pt')
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
    
    new_tokens = output[:, inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()

def extract_json(text):
    if not text:
        return None
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.I)
    match = re.search(r'\{.*\}', text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None
