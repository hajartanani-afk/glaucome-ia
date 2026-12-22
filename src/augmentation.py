"""US5 : augmentation des données, appliquée uniquement à l'ensemble d'entraînement."""
import csv

import tensorflow as tf

from src.config import CLASS_NAMES, IMG_SIZE, RAW_DIR, SEED, SPLITS_CSV

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(15 / 360, fill_mode="constant"),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
], name="augmentation")


def _lire(chemin, label):
    img = tf.io.decode_image(tf.io.read_file(chemin), channels=3, expand_animations=False)
    return tf.image.resize(img, IMG_SIZE), label


def charger(split, batch_size=32):
    """split = "train", "val" ou "test". Images en 0-255 ; augmentées si train."""
    chemins, labels = [], []
    with open(SPLITS_CSV, encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            if ligne["split"] == split:
                y = 0 if ligne["label"] == "normal" else 1
                chemins.append(str(RAW_DIR / CLASS_NAMES[y] / ligne["file"]))
                labels.append([float(y)])
    ds = tf.data.Dataset.from_tensor_slices((chemins, labels))
    if split == "train":
        ds = ds.shuffle(len(chemins), seed=SEED)
    ds = ds.map(_lire).batch(batch_size)
    if split == "train":
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y))
    return ds


if __name__ == "__main__":
    for nom in ("train", "val", "test"):
        total = sum(len(y) for _, y in charger(nom))
        print(f"{nom} : {total} images")
