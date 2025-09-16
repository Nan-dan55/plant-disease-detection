import os
import tensorflow as tf
import tensorflow_datasets as tfds

TARGET_CLASSES = [
    'Corn___Common_rust',
    'Potato___Early_blight',
    'Tomato___Bacterial_spot',
]

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 5
MODEL_OUT = 'plant_disease_model.h5'

def filter_classes(example):
    label_str = example['label'].numpy()
    return label_str in TARGET_CLASSES

def build_datasets():
    ds, info = tfds.load('plant_village', split='train', with_info=True, as_supervised=False)
    class_names = info.features['label'].names
    name_to_index = {name: idx for idx, name in enumerate(class_names)}
    selected_indices = [name_to_index[c] for c in TARGET_CLASSES]

    def keep_selected(x):
        lbl = tf.cast(x['label'], tf.int32)
        return tf.reduce_any(tf.equal(lbl, tf.constant(selected_indices, dtype=tf.int32)))

    def to_xy(x):
        image = tf.cast(x['image'], tf.float32)
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
        image = image / 255.0
        label = tf.cast(x['label'], tf.int32)
        # map global label to 0..2
        table = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(
                keys=tf.constant(selected_indices, dtype=tf.int32),
                values=tf.constant(list(range(len(TARGET_CLASSES))), dtype=tf.int32)
            ),
            default_value=-1
        )
        new_label = table.lookup(label)
        new_label = tf.one_hot(new_label, depth=len(TARGET_CLASSES))
        return image, new_label

    # Build class-balanced splits
    per_class_train = 800
    per_class_val = 200
    train_parts = []
    val_parts = []
    for idx in selected_indices:
        def filt(x, idx=idx):
            return tf.equal(tf.cast(x['label'], tf.int32), tf.cast(idx, tf.int32))
        d = ds.filter(filt).shuffle(2048, reshuffle_each_iteration=True)
        train_parts.append(d.take(per_class_train))
        val_parts.append(d.skip(per_class_train).take(per_class_val))

    train_ds = None
    for part in train_parts:
        mapped = part.map(to_xy, num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = mapped if train_ds is None else train_ds.concatenate(mapped)

    val_ds = None
    for part in val_parts:
        mapped = part.map(to_xy, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = mapped if val_ds is None else val_ds.concatenate(mapped)

    train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds

def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = False
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(TARGET_CLASSES), activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    train_ds, val_ds = build_datasets()
    model = build_model()
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
    model.save(MODEL_OUT)
    print('Saved model to', MODEL_OUT)

if __name__ == '__main__':
    main()


