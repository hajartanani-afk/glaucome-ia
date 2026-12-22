import tensorflow as tf

def construire_modele(weights="imagenet"):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights=weights)
    base.trainable = False  # on garde les poids appris sur ImageNet

    entree = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(entree)  # pixels entre -1 et 1
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    sortie = tf.keras.layers.Dense(1, activation="sigmoid")(x)  # probabilité de glaucome

    modele = tf.keras.Model(entree, sortie)
    modele.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                   loss="binary_crossentropy", metrics=["accuracy"])
    return modele

if __name__ == "__main__":
    modele = construire_modele()
    modele.summary()
    print("Modèle US6 compilé avec succès")
