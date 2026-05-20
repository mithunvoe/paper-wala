import glob
import os
import re

import tensorflow as tf
from tensorflow.keras import layers

# ── Paths & Hyperparameters ────────────────────────────────────────────────────
DATA_DIR = "../Aug/"
IMG_HEIGHT = 256
IMG_WIDTH = 256
# 1024x1024 conv feature maps need tens of GB at batch=64 (~40GB activations +
# gradients across the stack), which OOMs this machine; 256x256 cuts memory ~16x to
# the ~500MB range. GAP still outputs 256-dim so weight transfer from the ANN is
# unaffected.
BATCH_SIZE = 64

# Dense head dims — must match the ANN checkpoint exactly
DENSE1 = 256
DENSE2 = 128
DROPOUT_RATE = 0.3

# CNN backbone: filter count per conv block; last entry must equal DENSE1
# so GAP output (=last filter count) feeds Dense(256→128) with identical shape to ANN
CNN_FILTERS = [32, 64, 128, 256]

# Two-phase training:
#   Phase 1 (epochs 1..PHASE1_EPOCHS)  — transferred layers frozen, train backbone + Dense(256)
#   Phase 2 (epoch PHASE1_EPOCHS+1..)  — unfreeze all, fine-tune at lower LR
PHASE1_EPOCHS = 10
PHASE2_LR = 1e-5

TOTAL_EPOCHS = 50
SAVE_EVERY_N_EPOCHS = 10

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANN_CKPT = os.path.join(
    SCRIPT_DIR,
    "checkpoints_ann",
    "h1024_w1024_c2_d256-128_dr30",
    "ckpt-epoch-050.keras",
)
CHECKPOINT_ROOT = os.path.join(SCRIPT_DIR, "checkpoints_cnn_transfer")
CHECKPOINT_PATTERN = re.compile(r"ckpt-epoch-(\d+)\.keras$")


# ── Helpers ───────────────────────────────────────────────────────────────────

def checkpoint_dir_for_run(img_h, img_w, num_classes, filters, d1, d2, dropout):
    dr = int(round(float(dropout) * 100))
    f_tag = "-".join(str(f) for f in filters)
    tag = f"h{img_h}_w{img_w}_c{num_classes}_f{f_tag}_d{d1}-{d2}_dr{dr}"
    return os.path.join(CHECKPOINT_ROOT, tag)


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None, 0
    paths = glob.glob(os.path.join(checkpoint_dir, "ckpt-epoch-*.keras"))
    if not paths:
        return None, 0

    def epoch_num(p):
        m = CHECKPOINT_PATTERN.search(os.path.basename(p))
        return int(m.group(1)) if m else -1

    best = max(paths, key=epoch_num)
    return best, epoch_num(best)


# ── Model ─────────────────────────────────────────────────────────────────────

def build_cnn(img_h, img_w, num_classes, filters, d1, d2, dropout):
    """
    CNN backbone → GAP → Dense(d1) → Dropout → Dense(d2) → Dense(num_classes)

    The last two Dense layers use the same weight shapes as the ANN's trained head
    (d1→d2 and d2→num_classes), so ANN weights can be transferred directly.
    Dense(d1) is new because the ANN's Dense(d1) took a 3M-dim flattened input
    while here it takes GAP output (filters[-1] dims).
    """
    inputs = tf.keras.Input(shape=(img_h, img_w, 3), name="input")
    x = layers.Rescaling(1.0 / 255, name="rescaling")(inputs)

    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"conv{i+1}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i+1}")(x)

    # GAP collapses (H, W, filters[-1]) → (filters[-1],); filters[-1] must equal d1
    assert filters[-1] == d1, (
        f"Last CNN filter count ({filters[-1]}) must equal DENSE1 ({d1}) "
        "so Dense(d2) weight shape matches the ANN checkpoint."
    )
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dense(d1, activation="relu", name="dense1")(x)   # new — not from ANN
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(d2, activation="relu", name="dense2")(x)   # transferred from ANN
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)  # transferred

    return tf.keras.Model(inputs, outputs, name="cnn_transfer")


def transfer_ann_head(cnn_model, ann_ckpt_path):
    """
    Copy the trained Dense(128) and Dense(2) weights from the ANN checkpoint into
    the CNN's dense2 and output layers.  dense1 is NOT transferred because the ANN's
    Dense(256) took a 3M-dim flattened input while the CNN's takes GAP(256) output.
    """
    print(f"Loading ANN checkpoint for weight transfer: {ann_ckpt_path}")
    ann = tf.keras.models.load_model(ann_ckpt_path)

    # ANN Sequential: [Rescaling(0), Flatten(1), Dense256(2), Dropout(3), Dense128(4), Dense2(5)]
    # Locate by output shape to be safe against any index drift
    ann_dense2 = next(
        l for l in ann.layers
        if isinstance(l, layers.Dense) and l.units == 128
    )
    ann_output = next(
        l for l in ann.layers
        if isinstance(l, layers.Dense) and l.units == cnn_model.output_shape[-1]
        and l is not ann_dense2
    )

    cnn_model.get_layer("dense2").set_weights(ann_dense2.get_weights())
    cnn_model.get_layer("output").set_weights(ann_output.get_weights())

    w2, b2 = ann_dense2.get_weights()
    wo, bo = ann_output.get_weights()
    print(f"  dense2  ← ANN {ann_dense2.name}  weights {w2.shape} bias {b2.shape}")
    print(f"  output  ← ANN {ann_output.name}   weights {wo.shape} bias {bo.shape}")
    print("  dense1  — not transferred (ANN input dim 3M ≠ CNN GAP dim 256)")
    del ann


# ── Callbacks ─────────────────────────────────────────────────────────────────

class SaveEpochCheckpoint(tf.keras.callbacks.Callback):
    def __init__(self, checkpoint_dir, save_every, total_epochs):
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.save_every = max(1, int(save_every))
        self.total_epochs = int(total_epochs)

    def on_epoch_end(self, epoch, logs=None):
        completed = epoch + 1
        if completed % self.save_every == 0 or completed == self.total_epochs:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            path = os.path.join(self.checkpoint_dir, f"ckpt-epoch-{completed:03d}.keras")
            self.model.save(path)
            reason = "final" if completed == self.total_epochs else "interval"
            print(f"Saved checkpoint ({reason}): {path}")


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )


# ── Data ──────────────────────────────────────────────────────────────────────

print("Loading augmented dataset...")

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
    IMG_HEIGHT, IMG_WIDTH, num_classes, CNN_FILTERS, DENSE1, DENSE2, DROPOUT_RATE
)
print(f"Checkpoint directory: {CHECKPOINT_DIR}")

# ── Resume or build ────────────────────────────────────────────────────────────

latest_ckpt, completed = find_latest_checkpoint(CHECKPOINT_DIR)

if latest_ckpt:
    print(f"Resuming from checkpoint: {latest_ckpt} ({completed} epoch(s) already done)")
    model = tf.keras.models.load_model(latest_ckpt)
    # A checkpoint saved at exactly PHASE1_EPOCHS still has dense2/output frozen
    # (phase 1 ended but phase 2 compile never happened). Detect and fix that here.
    if completed >= PHASE1_EPOCHS and not model.get_layer("dense2").trainable:
        print("Detected phase-1 boundary checkpoint — unfreezing for phase 2.")
        model.get_layer("dense2").trainable = True
        model.get_layer("output").trainable = True
        compile_model(model, PHASE2_LR)
else:
    completed = 0
    model = build_cnn(IMG_HEIGHT, IMG_WIDTH, num_classes, CNN_FILTERS, DENSE1, DENSE2, DROPOUT_RATE)
    if os.path.exists(ANN_CKPT):
        transfer_ann_head(model, ANN_CKPT)
        model.get_layer("dense2").trainable = False
        model.get_layer("output").trainable = False
        print(f"Phase 1: dense2 + output frozen for first {PHASE1_EPOCHS} epochs.")
    else:
        print(f"WARNING: ANN checkpoint not found at {ANN_CKPT}. Training from scratch.")
    compile_model(model, 3e-4)

model.summary()
print(f"Checkpoints → {CHECKPOINT_DIR}")

# ── Train ──────────────────────────────────────────────────────────────────────

save_cb = SaveEpochCheckpoint(CHECKPOINT_DIR, SAVE_EVERY_N_EPOCHS, TOTAL_EPOCHS)

if completed >= TOTAL_EPOCHS:
    print(f"Nothing to train: {completed} >= TOTAL_EPOCHS ({TOTAL_EPOCHS}). "
          "Increase TOTAL_EPOCHS or remove checkpoints to start over.")
else:
    # ── Phase 1 ───────────────────────────────────────────────────────────────
    if completed < PHASE1_EPOCHS:
        print(f"\nPhase 1: epochs {completed + 1}–{PHASE1_EPOCHS} "
              f"(dense2+output frozen, LR=3e-4)")
        model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=PHASE1_EPOCHS,
            initial_epoch=completed,
            callbacks=[save_cb],
        )
        completed = PHASE1_EPOCHS
        # Transition: unfreeze + recompile OUTSIDE model.fit to avoid nulling train_function
        model.get_layer("dense2").trainable = True
        model.get_layer("output").trainable = True
        compile_model(model, PHASE2_LR)
        print(f"[Phase 2] Unfroze dense2+output, recompiled with LR={PHASE2_LR}")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    if completed < TOTAL_EPOCHS:
        print(f"\nPhase 2: epochs {completed + 1}–{TOTAL_EPOCHS} "
              f"(all layers trainable, LR={PHASE2_LR})")
        model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=TOTAL_EPOCHS,
            initial_epoch=completed,
            callbacks=[save_cb],
        )

print("CNN transfer learning training complete.")
