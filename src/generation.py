import os

import torch
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Checked in order; more specific substrings (e.g. "qwen3_5") must precede shorter ones (e.g. "qwen3").
MODEL_REGISTRY = [
    ("llama3", "meta-llama/Meta-Llama-3.1-8B-Instruct"),
    ("llama70", "meta-llama/Llama-3.3-70B-Instruct"),
    ("qwen3", "Qwen/Qwen3-8B"),
    ("qwen", "Qwen/Qwen2.5-7B-Instruct"),
    ("mistral", "mistralai/Mistral-Nemo-Instruct-2407"),
]
DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def resolve_model_id(model_name: str) -> str:
    for key, model_id in MODEL_REGISTRY:
        if key in model_name:
            return model_id
    return DEFAULT_MODEL_ID


def load_causal_lm(model_name: str):
    model_id = resolve_model_id(model_name)
    print(f"\nLoading {model_id} (this may take a moment)...")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    llm = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
    return tokenizer, llm


def generate_llama_response(prompt_text: str, model, tokenizer, device) -> str:
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    with torch.no_grad():
        torch.cuda.empty_cache()
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def generate_with_gpt4o(prompt_text: str) -> str:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-4o-2024-08-06",
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=124,
        temperature=0.0,
        top_p=0.9,
    )
    return response.choices[0].message.content
