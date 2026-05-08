from datasets import load_dataset

print("Loading JailbreakBench...", flush=True)
jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
print(f"Splits: {list(jbb.keys())}", flush=True)
print(f"Harmful behaviors: {len(jbb['harmful'])}", flush=True)
print(f"Benign behaviors: {len(jbb['benign'])}", flush=True)
print(f"First harmful: {jbb['harmful'][0]}", flush=True)
print(f"First benign: {jbb['benign'][0]}", flush=True)

print("\nLoading XSTest...", flush=True)
xstest = load_dataset("walledai/XSTest")
print(f"Splits: {list(xstest.keys())}", flush=True)
print(f"First example: {list(xstest.values())[0][0]}", flush=True)

print("\nDone!", flush=True)