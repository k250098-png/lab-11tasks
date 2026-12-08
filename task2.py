import numpy as np

layer_sizes = [3, 4, 3, 2]
np.random.seed(7)
X = np.random.rand(6, 3)

def relu(z):    return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-z))
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def init_params(layer_sizes, seed):
    rng = np.random.RandomState(seed)
    params = {}
    for l in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[l - 1], layer_sizes[l]
        params[f"W{l}"] = rng.randn(n_in, n_out) * 0.5
        params[f"b{l}"] = np.zeros((1, n_out))
    return params

params = init_params(layer_sizes, seed=7)

print("--- (a) Parameter shapes ---")
total_code = 0
for l in range(1, len(layer_sizes)):
    W, b = params[f"W{l}"], params[f"b{l}"]
    print(f"W{l}: {W.shape}   b{l}: {b.shape}")
    total_code += W.size + b.size

print("\nParameters per layer (n*m + m):")
total_formula = 0
for l in range(1, len(layer_sizes)):
    n, m = layer_sizes[l - 1], layer_sizes[l]
    count = n * m + m
    total_formula += count
    print(f"  Layer {l}: {n}*{m} + {m} = {count}")
print("Total by formula:", total_formula)
print("Total counted in code:", total_code, "-> match?", total_formula == total_code)

def forward(X, params, hidden="relu", verbose=True):
    L = len(params) // 2
    cache = {"A0": X}
    A = X
    if verbose:
        print("Input shape:", A.shape)
    for l in range(1, L + 1):
        Z = A @ params[f"W{l}"] + params[f"b{l}"]
        if l == L:
            A = softmax(Z)
        elif hidden == "relu":
            A = relu(Z)
        else:
            A = sigmoid(Z)
        cache[f"Z{l}"] = Z
        cache[f"A{l}"] = A
        if verbose:
            print(f"After layer {l}: Z {Z.shape}, A {A.shape}")
    return A, cache

print("\n--- (b)/(c) Forward pass (ReLU hidden) ---")
probs, cache = forward(X, params, hidden="relu")
print("\nOutput probabilities:\n", np.round(probs, 4))
print("Predicted class of each sample:", np.argmax(probs, axis=1))
print("Row sums:", np.round(probs.sum(axis=1), 6))
print("Every row sums to 1?", np.allclose(probs.sum(axis=1), 1.0))

print("\n--- (d) Sigmoid hidden activation ---")
probs_s, cache_s = forward(X, params, hidden="sigmoid", verbose=False)
print("Output probabilities:\n", np.round(probs_s, 4))
print("Predicted classes:", np.argmax(probs_s, axis=1))

zeros_relu = int((cache["A1"] == 0).sum() + (cache["A2"] == 0).sum())
zeros_sig  = int((cache_s["A1"] == 0).sum() + (cache_s["A2"] == 0).sum())
total_hidden = cache["A1"].size + cache["A2"].size
print(f"\nExactly-zero hidden values (ReLU)   : {zeros_relu} / {total_hidden}")
print(f"Exactly-zero hidden values (sigmoid): {zeros_sig} / {total_hidden}")

print("""
Explanation:
ReLU(z) = max(0, z) outputs exactly 0 for every negative z, so many hidden
neurons are completely switched off (sparse activations).
Sigmoid(z) = 1/(1+e^-z) is always strictly between 0 and 1, so it can get very
close to 0 but is never exactly 0 -> every neuron passes some signal.""")
