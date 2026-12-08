import numpy as np
import matplotlib.pyplot as plt

x = np.array([0.6, -0.3, 0.8, 0.1])
w = np.array([0.5, 0.9, -0.4, 0.7])
b = -0.2

def sigmoid(z): return 1 / (1 + np.exp(-z))
def tanh(z):    return np.tanh(z)
def relu(z):    return np.maximum(0, z)

def neuron(x, w, b, activation):
    z = np.dot(w, x) + b
    funcs = {"sigmoid": sigmoid, "tanh": tanh, "relu": relu}
    return z, funcs[activation](z)

print("--- (a) Neuron output ---")
for name in ["sigmoid", "tanh", "relu"]:
    z, out = neuron(x, w, b, name)
    print(f"{name:8s} z = {z:.4f}   output = {out:.4f}")

def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)

def d_tanh(z):
    return 1 - np.tanh(z) ** 2

def d_relu(z):
    return np.where(z > 0, 1.0, 0.0)

z_vals = np.linspace(-6, 6, 400)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

ax[0].plot(z_vals, sigmoid(z_vals), label="Sigmoid")
ax[0].plot(z_vals, tanh(z_vals),    label="Tanh")
ax[0].plot(z_vals, relu(z_vals),    label="ReLU")
ax[0].set_title("Activation Functions")
ax[0].set_xlabel("z"); ax[0].set_ylabel("f(z)")
ax[0].legend(); ax[0].grid(alpha=0.3)

ax[1].plot(z_vals, d_sigmoid(z_vals), label="Sigmoid'")
ax[1].plot(z_vals, d_tanh(z_vals),    label="Tanh'")
ax[1].plot(z_vals, d_relu(z_vals),    label="ReLU'")
ax[1].set_title("Derivatives of Activation Functions")
ax[1].set_xlabel("z"); ax[1].set_ylabel("f'(z)")
ax[1].legend(); ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("task1_activations.png", dpi=120)
plt.show()

def softmax(s):
    s = np.asarray(s, dtype=float)
    e = np.exp(s - np.max(s))
    return e / e.sum()

scores = np.array([3.0, 1.0, 0.2, -1.0])
p = softmax(scores)
print("\n--- (d) Softmax ---")
print("scores        :", scores)
print("probabilities :", np.round(p, 4))
print("sum           :", p.sum(), "-> sums to 1?", np.isclose(p.sum(), 1.0))

p_shift = softmax(scores + 100)
print("\nscores + 100  :", scores + 100)
print("probabilities :", np.round(p_shift, 4))
print("Same as before?", np.allclose(p, p_shift))
print("Why: e^(s+100) = e^100 * e^s, and e^100 cancels in numerator and denominator.")
