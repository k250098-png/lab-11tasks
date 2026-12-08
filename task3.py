import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
OR   = np.array([0, 1, 1, 1])
NAND = np.array([1, 1, 1, 0])
XOR  = np.array([0, 1, 1, 0])

def step(z): return (z >= 0).astype(int)

class Perceptron:
    def __init__(self, lr=0.1, epochs=100):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = int(xi @ self.w + self.b >= 0)
                err = yi - pred
                self.w += self.lr * err * xi
                self.b += self.lr * err
        return self

    def predict(self, X):
        return step(X @ self.w + self.b)

print("--- (a) Single perceptron on logic gates ---")
for name, y in [("OR", OR), ("NAND", NAND), ("XOR", XOR)]:
    pred = Perceptron().fit(X, y).predict(X)
    ok = np.array_equal(pred, y)
    print(f"{name:5s} target={y.tolist()} predicted={pred.tolist()} -> {'LEARNED' if ok else 'FAILED'}")
print("XOR fails: no single straight line separates its two classes.")

W1 = np.array([[ 1, -1],
               [ 1, -1]])
b1 = np.array([-0.5, 1.5])
W2 = np.array([[1], [1]])
b2 = np.array([-1.5])

H   = step(X @ W1 + b1)
out = step(H @ W2 + b2).ravel()

print("\n--- (b) Hand-built 2-2-1 network ---")
print("Weights: W1 =", W1.tolist(), " b1 =", b1.tolist(), " W2 =", W2.ravel().tolist(), " b2 =", b2.tolist())
print("x1 x2 | h1(OR) h2(NAND) | output | XOR target")
for xi, hi, o, t in zip(X, H, out, XOR):
    print(f" {xi[0]}  {xi[1]} |   {hi[0]}       {hi[1]}     |   {o}    |   {t}")
print("Matches XOR?", np.array_equal(out, XOR))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, pts, title, labels in [(ax[0], X, "Input space (x1, x2)", ("x1", "x2")),
                              (ax[1], H, "Hidden space (h1, h2)", ("h1 (OR)", "h2 (NAND)"))]:
    a.scatter(pts[XOR == 0, 0], pts[XOR == 0, 1], c="tab:red", marker="o", s=180, label="XOR = 0")
    a.scatter(pts[XOR == 1, 0], pts[XOR == 1, 1], c="tab:blue", marker="s", s=180, label="XOR = 1")
    for p, t in zip(pts, XOR):
        a.annotate(f"({p[0]},{p[1]})", p, textcoords="offset points", xytext=(8, 8))
    a.set_title(title); a.set_xlabel(labels[0]); a.set_ylabel(labels[1])
    a.set_xlim(-0.5, 1.5); a.set_ylim(-0.5, 1.5); a.grid(alpha=0.3)
t = np.linspace(-0.5, 1.5, 10)
ax[1].plot(t, 1.5 - t, "k--", label="separating line h1 + h2 = 1.5")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
plt.savefig("task3_xor_spaces.png", dpi=120)
plt.show()

print("""
Explanation:
In input space the XOR=1 points (0,1),(1,0) and XOR=0 points (0,0),(1,1) sit on
opposite diagonals -> no single line separates them.
The hidden layer maps (0,0)->(0,1), (0,1)->(1,1), (1,0)->(1,1), (1,1)->(1,0).
Both XOR=1 inputs land on the same point (1,1), and the XOR=0 points land at
(0,1) and (1,0). Now one line (h1 + h2 = 1.5) separates the classes, so the
output neuron only needs a linear decision. The hidden layer re-represents the data.""")

print("--- (d) MLPClassifier (tanh, lbfgs, max_iter=1000) ---")
for size in [(2,), (4,)]:
    solved = 0
    for rs in range(10):
        clf = MLPClassifier(hidden_layer_sizes=size, activation="tanh",
                            solver="lbfgs", max_iter=1000, random_state=rs)
        clf.fit(X, XOR)
        if np.array_equal(clf.predict(X), XOR):
            solved += 1
    print(f"hidden_layer_sizes={size}: solved XOR in {solved}/10 runs")

print("""
Comment: 2 hidden neurons is the minimum that can represent XOR, but training
can get stuck in a bad local minimum depending on the random initialisation, so
some runs fail. With 4 hidden neurons there is extra capacity and redundancy,
so almost every start finds a solution.""")
