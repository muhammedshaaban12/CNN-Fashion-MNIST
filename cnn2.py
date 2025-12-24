import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import random


fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

train_images = train_images / 255.0
test_images = test_images / 255.0

train_images = train_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)

class_names = [
    'T-shirt/Top','trouser','pullover','dress','coat',
    'sandal','shirt','sneaker','bag','ankle-boot'
]

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), padding="same",
                           activation='relu',
                           input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(64, (3,3), padding="same",
                           activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

model.fit(train_images, train_labels, epochs=10, batch_size=100)

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print("\nTest accuracy:", test_acc)

idx = random.randint(0, len(test_images) - 1)

prediction = model.predict(np.array([test_images[idx]]))
print("Random index:", idx)
print("Predicted class:", class_names[np.argmax(prediction)])
print("True class:", class_names[test_labels[idx]])

plt.imshow(test_images[idx].reshape(28,28), cmap='gray')
plt.title("Predicted: " + class_names[np.argmax(prediction)])
plt.axis('off')
plt.show()