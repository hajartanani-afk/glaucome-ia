import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(15 / 360, fill_mode="constant"),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
], name="augmentation")

def charger(dossier, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        dossier, image_size=(224, 224), batch_size=32,
        label_mode="binary", class_names=["normal", "glaucoma"],
        shuffle=shuffle, seed=42)

train_ds = charger("data_split/train", True)
val_ds = charger("data_split/val", False)
test_ds = charger("data_split/test", False)

# Augmentation UNIQUEMENT sur le train
train_aug = train_ds.map(lambda x, y: (augmentation(x, training=True), y))

if __name__ == "__main__":
    images, _ = next(iter(train_ds))
    img = images[0:1]
    plt.figure(figsize=(12, 6))
    for i in range(8):
        a = img if i == 0 else augmentation(img, training=True)
        plt.subplot(2, 4, i + 1)
        plt.imshow(a[0].numpy().astype("uint8"))
        plt.title("Originale" if i == 0 else f"Augmentée {i}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("exemples_us5.png", dpi=120)
    print("Image enregistrée : exemples_us5.png")
