"""
mnist_cnn.py
Reproducible MNIST CNN with dropout, callbacks, training plots, and model saving.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, utils, optimizers, losses, metrics

# -------------------------
# Config / Hyperparameters
# -------------------------
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

BATCH_SIZE = 128           # try 64,128,256
EPOCHS = 20                # early stopping will usually end earlier
LEARNING_RATE = 1e-3       # try 1e-3, 5e-4, 1e-4
DROPOUT_RATE = 0.4         # try 0.25, 0.4
MODEL_DIR = "mnist_model"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# -------------------------
# Load & preprocess MNIST
# -------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Expand dims to channel and convert to float32
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0
x_train = np.expand_dims(x_train, axis=-1)  # shape: (N,28,28,1)
x_test  = np.expand_dims(x_test, axis=-1)

# Hold-out validation split from training set
VAL_SPLIT = 0.1
num_val = int(len(x_train) * VAL_SPLIT)
x_val = x_train[:num_val]
y_val = y_train[:num_val]
x_train2 = x_train[num_val:]
y_train2 = y_train[num_val:]

# Convert labels to one-hot
num_classes = 10
y_train_ohe = utils.to_categorical(y_train2, num_classes)
y_val_ohe   = utils.to_categorical(y_val, num_classes)
y_test_ohe  = utils.to_categorical(y_test, num_classes)

print("Shapes:", x_train2.shape, y_train_ohe.shape, x_val.shape, x_test.shape)

# -------------------------
# Build model
# -------------------------
def build_model(input_shape=(28,28,1), dropout_rate=DROPOUT_RATE, lr=LEARNING_RATE):
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inp, outputs=out, name="mnist_cnn")

    opt = optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt,
                  loss=losses.CategoricalCrossentropy(),
                  metrics=[metrics.CategoricalAccuracy(name='accuracy')])
    return model

model = build_model()
model.summary()

# -------------------------
# Callbacks
# -------------------------
checkpoint_cb = callbacks.ModelCheckpoint(
    filepath=os.path.join(MODEL_DIR, "best_model.h5"),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

earlystop_cb = callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    mode="max",
    restore_best_weights=True,
    verbose=1
)

reduce_lr_cb = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

# -------------------------
# Data augmentation (optional)
# -------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.08),
    layers.RandomTranslation(0.06, 0.06)
], name="data_augmentation")

# Use augmentation during training by mapping batch generator
def make_dataset(x, y, batch_size=BATCH_SIZE, augment=False, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=1024, seed=SEED)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(lambda xb, yb: (data_augmentation(xb, training=True), yb),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(x_train2, y_train_ohe, augment=True)
val_ds = make_dataset(x_val, y_val_ohe, augment=False, shuffle=False)
test_ds = make_dataset(x_test, y_test_ohe, augment=False, shuffle=False)

# -------------------------
# Train
# -------------------------
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=[checkpoint_cb, earlystop_cb, reduce_lr_cb],
    verbose=2
)

# -------------------------
# Evaluate
# -------------------------
print("\nEvaluating best model on test set:")
best_model_path = os.path.join(MODEL_DIR, "best_model.h5")
if os.path.exists(best_model_path):
    best = tf.keras.models.load_model(best_model_path)
else:
    best = model

test_loss, test_acc = best.evaluate(test_ds, verbose=2)
print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

# -------------------------
# Plot training curves
# -------------------------
def plot_history(hist):
    plt.figure(figsize=(12,5))
    # Accuracy
    plt.subplot(1,2,1)
    plt.plot(hist.history['accuracy'], label='train_acc')
    plt.plot(hist.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    # Loss
    plt.subplot(1,2,2)
    plt.plot(hist.history['loss'], label='train_loss')
    plt.plot(hist.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'training_curves.png'))
    plt.show()

plot_history(history)

# -------------------------
# Save final model and a small report
# -------------------------
final_path = os.path.join(MODEL_DIR, "final_model.h5")
best.save(final_path)
print(f"Saved best model to: {final_path}")

# Save a tiny text report
with open(os.path.join(MODEL_DIR, "report.txt"), "w") as f:
    f.write(f"Test loss: {test_loss:.6f}\nTest accuracy: {test_acc:.6f}\n")
    f.write(f"Hyperparams: batch_size={BATCH_SIZE}, epochs={EPOCHS}, lr={LEARNING_RATE}, dropout={DROPOUT_RATE}\n")

print("Done.")
