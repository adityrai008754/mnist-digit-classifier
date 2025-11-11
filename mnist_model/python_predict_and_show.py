import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist

# Load the trained model
model = load_model('best_model.h5')

# Load MNIST test data
(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test.astype('float32') / 255.0
x_test = np.expand_dims(x_test, -1)  # shape -> (10000, 28, 28, 1)

# Select 10 random samples
rng = np.random.default_rng(42)
idx = rng.choice(len(x_test), size=10, replace=False)

# Predict
preds = model.predict(x_test[idx])
pred_labels = preds.argmax(axis=1)

# Plot results
plt.figure(figsize=(12, 4))
for i, ix in enumerate(idx):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[ix].squeeze(), cmap='gray')
    plt.title(f"GT: {y_test[ix]} | Pred: {pred_labels[i]}\nConf: {preds[i].max():.3f}")
    plt.axis('off')

plt.tight_layout()

# --- ✅ Save automatically instead of showing ---
output_path = 'predictions.png'
plt.savefig(output_path)
print(f"\n✅ Predictions saved as '{output_path}' in the current folder!\n")

# Optional: also print summary of predictions in console
for i in range(10):
    print(f"Image {i+1}: GT={y_test[idx[i]]}, Pred={pred_labels[i]}, Conf={preds[i].max():.3f}")
