import glob
import os
import re

import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Define Paths and Hyperparameters
# Assuming this script is run from inside the 'Model' folder
DATA_DIR = "../Aug/"
IMG_HEIGHT = 1024
IMG_WIDTH = 1024
BATCH_SIZE = 128
# Architecture (must match checkpoint — encoded in checkpoint folder name)
DENSE1 = 256
DENSE2 = 128
DROPOUT_RATE = 0.3

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_ROOT = os.path.join(SCRIPT_DIR, "checkpoints_ann")
# Total epochs you want across all runs (e.g. 10 now, then increase to 30 for the next run)
TOTAL_EPOCHS = 50
# Persist checkpoint every N completed epochs (always saves after the last epoch of TOTAL_EPOCHS too)
SAVE_EVERY_N_EPOCHS = 10
CHECKPOINT_PATTERN = re.compile(r"ckpt-epoch-(\d+)\.keras$")


def checkpoint_dir_for_run(img_h, img_w, num_classes, d1, d2, dropout):
    """
    One folder per config: resolution, class count, hidden widths, dropout.
    Change IMG_* / classes / DENSE* / DROPOUT_RATE → new folder (no wrong resume).
    """
    dr = int(round(float(dropout) * 100))
    tag = f"h{img_h}_w{img_w}_c{num_classes}_d{d1}-{d2}_dr{dr}"
    return os.path.join(CHECKPOINT_ROOT, tag)


def find_latest_checkpoint(checkpoint_dir):
    """Return (path, completed_epoch_count) for the latest ckpt, or (None, 0)."""
    if not os.path.isdir(checkpoint_dir):
        return None, 0
    paths = glob.glob(os.path.join(checkpoint_dir, "ckpt-epoch-*.keras"))
    if not paths:
        return None, 0

    def epoch_from_path(p):
        m = CHECKPOINT_PATTERN.search(os.path.basename(p))
        return int(m.group(1)) if m else -1

    best = max(paths, key=epoch_from_path)
    return best, epoch_from_path(best)


class SaveEpochCheckpoint(tf.keras.callbacks.Callback):
    """Save full model on a fixed epoch interval (+ final epoch) for resume (weights + optimizer)."""

    def __init__(self, checkpoint_dir, save_every_n_epochs, total_epochs):
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.save_every = max(1, int(save_every_n_epochs))
        self.total_epochs = int(total_epochs)

    def on_epoch_end(self, epoch, logs=None):
        # epoch follows fit(): runs initial_epoch .. total_epochs-1 (global index when resuming)
        completed = epoch + 1
        at_interval = completed % self.save_every == 0
        at_end = completed == self.total_epochs
        if not (at_interval or at_end):
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, f"ckpt-epoch-{completed:03d}.keras")
        self.model.save(path)
        reason = "final" if at_end else "interval"
        print(f"Saved checkpoint ({reason}): {path}")


print("Loading augmented dataset...")

# 2. Load the Dataset
# tf.keras handles the 'Real News' and 'Fake News' subfolders automatically
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Classes detected: {class_names}")

CHECKPOINT_DIR = checkpoint_dir_for_run(
    IMG_HEIGHT, IMG_WIDTH, num_classes, DENSE1, DENSE2, DROPOUT_RATE
)
print(f"Checkpoint directory (this config): {CHECKPOINT_DIR}")

latest_ckpt, completed = find_latest_checkpoint(CHECKPOINT_DIR)

if latest_ckpt:
    print(f"Resuming from checkpoint: {latest_ckpt} ({completed} epoch(s) already done)")
    model = tf.keras.models.load_model(latest_ckpt)
    initial_epoch = completed
else:
    initial_epoch = 0
    # 3. Build the Baseline Standard Neural Network (ANN)
    model = models.Sequential(
        [
            layers.Rescaling(1.0 / 255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
            layers.Flatten(),
            layers.Dense(DENSE1, activation="relu"),
            layers.Dropout(DROPOUT_RATE),
            layers.Dense(DENSE2, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

model.summary()

if initial_epoch >= TOTAL_EPOCHS:
    print(
        f"Nothing to train: initial_epoch ({initial_epoch}) >= TOTAL_EPOCHS ({TOTAL_EPOCHS}). "
        "Increase TOTAL_EPOCHS or remove checkpoints to start over."
    )
else:
    print(
        f"\nTraining from epoch {initial_epoch + 1} to {TOTAL_EPOCHS} "
        f"({TOTAL_EPOCHS - initial_epoch} epoch(s) this run). "
        f"Save every {SAVE_EVERY_N_EPOCHS} epoch(s), plus final epoch. "
        f"Checkpoints -> {CHECKPOINT_DIR}\n"
    )
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=TOTAL_EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=[
            SaveEpochCheckpoint(
                CHECKPOINT_DIR,
                save_every_n_epochs=SAVE_EVERY_N_EPOCHS,
                total_epochs=TOTAL_EPOCHS,
            )
        ],
    )

print("Baseline training complete. Ready to evaluate against future CNN implementation.")
