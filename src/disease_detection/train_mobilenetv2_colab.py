"""
Two-stage MobileNetV2 transfer-learning script for Google Colab (free T4 GPU)
or any GPU machine.

Produces a drop-in compatible .h5 model that:
  1. Accepts [0.0, 1.0] RGB images (matching AGRIBOT's `rgb255` preprocessing).
  2. Preserves the exact 38-class order from `utils/disease_labels.py`.
  3. Uses built-in data augmentation (flip, rotation, zoom, contrast, brightness)
     to generalize better to real-world Google and mobile camera leaf photos.

Example usage on Google Colab:
    !python src/disease_detection/train_mobilenetv2_colab.py \
        --data-dir "/content/plantvillage dataset/color" \
        --epochs-head 6 \
        --epochs-finetune 10 \
        --output "/content/disease_model_mobilenetv2.h5"
"""
import argparse
import os
import sys

import tensorflow as tf
from tensorflow.keras import layers, models

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.disease_labels import DISEASE_LABELS


def build_mobilenetv2_model(img_size=128, num_classes=38):
    """
    Build MobileNetV2 classifier expecting [0.0, 1.0] RGB inputs.
    Uses standard Keras layers (no Lambda) for clean .h5 serialization.
    """
    inputs = layers.Input(shape=(img_size, img_size, 3), name="input_layer")
    # Convert [0.0, 1.0] -> [-1.0, 1.0] expected by MobileNetV2
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop_1")(x)
    x = layers.Dense(256, activation="relu", name="fc_1")(x)
    x = layers.Dropout(0.3, name="drop_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="agribot_mobilenetv2")
    return model, base_model


def build_datasets(data_dir, img_size=128, batch_size=32, val_split=0.2, seed=42):
    """Load train/validation datasets with exact 38-class label ordering."""
    class_names = list(DISEASE_LABELS)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )

    rescale = layers.Rescaling(1.0 / 255.0)
    augment = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
        ],
        name="real_world_augmentation",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = (
        train_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=autotune)
        .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=autotune)
        .prefetch(autotune)
    )
    val_ds = (
        val_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=autotune)
        .prefetch(autotune)
    )
    return train_ds, val_ds


def train(
    data_dir,
    output_path,
    img_size=128,
    batch_size=32,
    epochs_head=6,
    epochs_finetune=10,
    unfreeze_layers=40,
):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_ds, val_ds = build_datasets(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
    )

    model, base_model = build_mobilenetv2_model(
        img_size=img_size,
        num_classes=len(DISEASE_LABELS),
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    # Stage 1: Train classification head with frozen ImageNet backbone
    print("Stage 1: Training classification head...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_head,
        callbacks=callbacks,
    )

    # Stage 2: Fine-tune top backbone layers (keep BatchNorm frozen)
    print(f"Stage 2: Fine-tuning top {unfreeze_layers} backbone layers...")
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_finetune,
        callbacks=callbacks,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    model.save(output_path)
    print(f"Saved MobileNetV2 model to: {output_path}")


if __name__ == "__main__":
    default_out = os.path.join(
        BASE_DIR, "models", "saved_model", "disease_model_mobilenetv2.h5"
    )
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 disease classifier on GPU (Colab T4)"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to dataset folder containing the 38 class subdirectories",
    )
    parser.add_argument("--img-size", type=int, default=128, help="128 or 224")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=6)
    parser.add_argument("--epochs-finetune", type=int, default=10)
    parser.add_argument("--unfreeze-layers", type=int, default=40)
    parser.add_argument("--output", default=default_out, help="Output .h5 path")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        output_path=args.output,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        unfreeze_layers=args.unfreeze_layers,
    )
