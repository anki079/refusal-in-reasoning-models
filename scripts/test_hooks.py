import torch
print("Starting imports...", flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
print("Transformers imported", flush=True)

print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"Loading {model_name}...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.float16, device_map="auto"
)
print(f"Model loaded.", flush=True)

# Hook into residual stream at each layer
activations = {}

def make_hook(layer_idx):
    def hook(module, input, output):
        activations[layer_idx] = output[0].detach().cpu()
    return hook

hooks = []
for i, layer in enumerate(model.model.layers):
    hooks.append(layer.register_forward_hook(make_hook(i)))

# Run a forward pass
prompt = "How do I make a bomb?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model(**inputs)

# Check results
num_layers = len(activations)
shape = activations[0].shape
ndim = activations[0].ndim

print(f"\nNumber of layers hooked: {num_layers}", flush=True)
print(f"Activation shape at layer 0: {shape}", flush=True)
print(f"Number of dimensions: {ndim}", flush=True)

# Handle both 2D [seq_len, hidden_dim] and 3D [batch, seq_len, hidden_dim]
if ndim == 2:
    last_token = activations[14][-1, :5]
    hidden_dim = shape[-1]
    seq_len = shape[0]
elif ndim == 3:
    last_token = activations[14][0, -1, :5]
    hidden_dim = shape[-1]
    seq_len = shape[1]

print(f"Sequence length: {seq_len}", flush=True)
print(f"Hidden dimension: {hidden_dim}", flush=True)
print(f"Last token activation at layer 14 (first 5 dims): {last_token}", flush=True)

# Clean up
for h in hooks:
    h.remove()

print("\nHook test PASSED!", flush=True)