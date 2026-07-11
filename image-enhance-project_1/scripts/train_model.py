"""
Обучение компактной MLP (37 -> 16 -> 7) на синтетическом датасете
(scripts/generate_dataset.py), затем экспорт весов в JSON для
собственного forward-pass на чистом JS (без зависимости от TF.js в проде,
что важно для бюджета 10 МБ и низкого расхода CPU/RAM).

Архитектура специально маленькая: ~37*16 + 16*7 ≈ 700 параметров,
итоговый model.json занимает считанные КБ.
"""
import json
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = np.load("/home/claude/project/scripts/dataset.npz")
X, Y = data["X"], data["Y"]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=0)

x_scaler = StandardScaler().fit(X_train)
Xtr = x_scaler.transform(X_train)
Xte = x_scaler.transform(X_test)

model = MLPRegressor(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="adam",
    max_iter=800,
    random_state=0,
    learning_rate_init=0.01,
    alpha=1e-4,
)
model.fit(Xtr, Y_train)

pred = model.predict(Xte)
mae = np.abs(pred - Y_test).mean(axis=0)
print("Test MAE per output:", mae)
print("Overall MAE:", mae.mean())

# --- Export to plain JSON: fold the StandardScaler into layer 1 so the
# JS runtime only needs raw features + a stack of (W, b, relu?) layers.
W1, b1 = model.coefs_[0], model.intercepts_[0]   # (37,16), (16,)
W2, b2 = model.coefs_[1], model.intercepts_[1]   # (16,7), (7,)

mean, scale = x_scaler.mean_, x_scaler.scale_
# scaled = (x - mean) / scale
# layer1_pre = scaled @ W1 + b1 = (x @ (W1/scale[:,None])) + (b1 - (mean/scale) @ W1)
W1_folded = W1 / scale[:, None]
b1_folded = b1 - (mean / scale) @ W1

export = {
    "meta": {
        "description": "Tiny MLP distilled from classical auto-enhance heuristics "
                        "(white balance / contrast stretch / adaptive saturation). "
                        "Inputs: 37 image-statistics features. "
                        "Outputs: [wbR, wbG, wbB, blackPoint, whitePoint, gamma, satGain]",
        "input_dim": int(X.shape[1]),
        "hidden_dim": 16,
        "output_dim": 7,
        "test_mae": mae.tolist(),
    },
    "layers": [
        {"W": W1_folded.tolist(), "b": b1_folded.tolist(), "activation": "relu"},
        {"W": W2.tolist(), "b": b2.tolist(), "activation": "linear"},
    ],
}

with open("/home/claude/project/model/enhancer-model.json", "w") as f:
    json.dump(export, f)

import os
size_kb = os.path.getsize("/home/claude/project/model/enhancer-model.json") / 1024
print(f"model.json size: {size_kb:.1f} KB")
