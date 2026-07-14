"""Train ResNet50 brain tumor classifier on local dataset."""
import datetime
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras.applications.resnet import ResNet50
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data_utils import (
    DATASET_DIR,
    IMAGE_SIZE,
    LABELS,
    LOGS_DIR,
    MODELS_DIR,
    dataset_summary,
    load_dataset,
)

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001


def build_model(image_size: int = IMAGE_SIZE) -> Model:
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(image_size, image_size, 3),
    )
    base_model.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(len(LABELS), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Training loss")
    axes[0].plot(history.history["val_loss"], label="Validation loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="Training accuracy")
    axes[1].plot(history.history["val_accuracy"], label="Validation accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    print("TensorFlow version:", tf.__version__)
    print("Available devices:", tf.config.list_physical_devices())

    dataset_summary(DATASET_DIR)
    print("\nLoading and preprocessing images...")
    x_train, x_val, x_test, y_train, y_val, y_test = load_dataset()

    print(f"x_train: {x_train.shape}")
    print(f"x_val:   {x_val.shape}")
    print(f"x_test:  {x_test.shape}")

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
    )
    datagen.fit(x_train)

    model = build_model()
    model.summary()

    logdir = os.path.join(LOGS_DIR, datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            min_delta=0.001,
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=5,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        TensorBoard(log_dir=logdir, histogram_freq=1),
    ]

    print("\nStarting training...")
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_history(history, os.path.join(MODELS_DIR, "training_curves.png"))

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=LABELS))

    plot_confusion_matrix(y_true, y_pred, os.path.join(MODELS_DIR, "confusion_matrix.png"))
    model.save(os.path.join(MODELS_DIR, "final_model.keras"))
    print(f"\nModel saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
