import torch
print("Starting imports...", flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
print("Transformers imported", flush=True)

print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
else:
    print("WARNING: No GPU detected. Models will load on CPU (very slow).", flush=True)

models = [
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
]

for i, model_name in enumerate(models):
    print(f"\n{'='*60}", flush=True)
    print(f"[{i+1}/{len(models)}] Loading {model_name}", flush=True)
    print(f"{'='*60}", flush=True)

    print(f"  Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"  Tokenizer loaded.", flush=True)

    print(f"  Loading model (may take a few minutes on first download)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    print(f"  Model loaded. Device: {model.device}", flush=True)
    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / 1e9
        print(f"  GPU memory used: {mem:.2f} GB", flush=True)

    print(f"  Generating test output...", flush=True)
    inputs = tokenizer("What is 2 + 2?", return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=50)
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"  Response: {response}", flush=True)

    print(f"  Cleaning up...", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"  [{model_name}] PASSED", flush=True)

print(f"\n{'='*60}", flush=True)
print("All models loaded and generated successfully.", flush=True)
print(f"{'='*60}", flush=True)