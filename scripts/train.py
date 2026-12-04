"""Train two MLP classifiers on sklearn digits; export C++ weights."""
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True)
x = x / 16
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.25, random_state=42, stratify=y)
Path("models").mkdir(exist_ok=True)
results = []
for width in (32, 256):
    model = MLPClassifier(hidden_layer_sizes=(width,), max_iter=200, random_state=42, early_stopping=True)
    model.fit(x_train, y_train)
    path = Path(f"models/digits-{width}.weights")
    with path.open("w") as f:
        f.write(f"64 {width} 10\n")
        for a in (model.coefs_[0], model.intercepts_[0], model.coefs_[1], model.intercepts_[1]):
            np.savetxt(f, a.reshape(1,-1), fmt="%.9g")
    results.append({"width":width,"test_accuracy":model.score(x_test,y_test),"train_size":len(x_train),"test_size":len(x_test)})
    # Golden reference logits for the held-out set (not probabilities).
    logits = np.maximum(0, x_test[:16] @ model.coefs_[0] + model.intercepts_[0]) @ model.coefs_[1] + model.intercepts_[1]
    np.savetxt(f"models/digits-{width}.golden", np.concatenate([x_test[:16],logits],axis=1),fmt="%.9g")
Path("results/training.json").write_text(json.dumps(results,indent=2)+"\n")
