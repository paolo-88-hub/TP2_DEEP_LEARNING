import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Chargement des données MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Division training/validation (90%/10%)
x_val = x_train[54000:]
y_val = y_train[54000:]
x_train = x_train[:54000]
y_train = y_train[:54000]

# Normalisation et reshape
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_val = x_val.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

# Conversion en catégories (one-hot encoding)
y_train = keras.utils.to_categorical(y_train, 10)
y_val = keras.utils.to_categorical(y_val, 10)
y_test = keras.utils.to_categorical(y_test, 10)

print(f"Training set: {x_train.shape}")
print(f"Validation set: {x_val.shape}")
print(f"Test set: {x_test.shape}")

# Création du modèle de base (sans régularisation)
model = keras.Sequential([
    keras.layers.Dense(512, activation='relu', input_shape=(784,)),
    keras.layers.Dense(10, activation='softmax')
])

# Compilation
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Affichage de l'architecture
model.summary()

# Entraînement avec validation
history = model.fit(
    x_train,
    y_train,
    epochs=20,  # Plus d'epochs pour voir l'overfitting
    batch_size=128,
    validation_data=(x_val, y_val),
    verbose=1
)

# Évaluation sur le test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")

# Visualisation des courbes d'apprentissage
plt.figure(figsize=(12, 4))

# Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss pendant l\'entraînement')
plt.legend()
plt.grid(True)

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy pendant l\'entraînement')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('exercice1_curves.png')
plt.show()

# Diagnostic Biais/Variance
print("\n" + "="*50)
print("DIAGNOSTIC BIAIS/VARIANCE")
print("="*50)
final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print(f"Training Loss finale: {final_train_loss:.4f}")
print(f"Validation Loss finale: {final_val_loss:.4f}")
print(f"Training Accuracy finale: {final_train_acc:.4f}")
print(f"Validation Accuracy finale: {final_val_acc:.4f}")

# Analyse
if final_train_acc < 0.90:
    print("\n⚠️ HIGH BIAS (Underfitting) détecté")
    print("Le modèle n'apprend pas bien les données d'entraînement")
elif final_val_acc < final_train_acc - 0.05:
    print("\n⚠️ HIGH VARIANCE (Overfitting) détecté")
    print("Le modèle apprend trop bien les données d'entraînement")
    print("mais généralise mal sur les données de validation")
else:
    print("\n✅ Modèle équilibré (Good fit)")