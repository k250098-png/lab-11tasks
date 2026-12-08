import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")

def relu(z): return np.maximum(0, z)
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

digits = load_digits()
print("--- (a) Dataset ---")
print("Samples :", digits.data.shape[0])
print("Features:", digits.data.shape[1])
print("Classes :", len(np.unique(digits.target)))

fig, axes = plt.subplots(1, 5, figsize=(10, 2.6))
for i in range(5):
    axes[i].imshow(digits.images[i], cmap="gray_r")
    axes[i].set_title(f"Label: {digits.target[i]}")
    axes[i].axis("off")
plt.tight_layout()
plt.savefig("task4_digits.png", dpi=120)
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)

print("\n--- (b) Models ---")
print(f"{'hidden_layer_sizes':>20} {'test acc':>9} {'params':>8} {'time (s)':>9}")
models = {}
for size in [(10,), (64,), (128, 64), (256, 128, 64)]:
    model = MLPClassifier(hidden_layer_sizes=size, max_iter=500, random_state=42)
    t0 = time.time()
    model.fit(X_train_s, y_train)
    elapsed = time.time() - t0
    n_params = sum(W.size for W in model.coefs_) + sum(b.size for b in model.intercepts_)
    acc = model.score(X_test_s, y_test)
    print(f"{str(size):>20} {acc:9.4f} {n_params:8d} {elapsed:9.2f}")
    models[size] = model

m = models[(128, 64)]
print("\n--- (c) Shapes for (128, 64) ---")
for i, (W, b) in enumerate(zip(m.coefs_, m.intercepts_), start=1):
    print(f"Layer {i}: W{i} {W.shape}   b{i} {b.shape}")
print("Data flow of one sample: 64 -> 128 -> 64 -> 10")
print("  (1,64) @ (64,128) -> (1,128) -> ReLU")
print("  (1,128) @ (128,64) -> (1,64) -> ReLU")
print("  (1,64) @ (64,10)  -> (1,10)  -> softmax -> 10 class probabilities")

print("\n--- (d) Manual predict_proba ---")
A = X_test_s[:5]
for i in range(len(m.coefs_) - 1):
    A = relu(A @ m.coefs_[i] + m.intercepts_[i])
manual = softmax(A @ m.coefs_[-1] + m.intercepts_[-1])
sk = m.predict_proba(X_test_s[:5])

print("Manual probabilities (rounded):\n", np.round(manual, 4))
print("Predicted:", manual.argmax(axis=1), " Actual:", y_test[:5])
print("np.allclose(manual, sklearn):", np.allclose(manual, sk))
