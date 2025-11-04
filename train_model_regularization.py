import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Chargement et préparation des données (même code que Ex1)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_val = x_train[54000:]
y_val = y_train[54000:]
x_train = x_train[:54000]
y_train = y_train[:54000]

x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_val = x_val.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

y_train = keras.utils.to_categorical(y_train, 10)
y_val = keras.utils.to_categorical(y_val, 10)
y_test = keras.utils.to_categorical(y_test, 10)

print("="*60)
print("COMPARAISON: SANS vs AVEC REGULARISATION")
print("="*60)

# --- MODÈLE 1: SANS RÉGULARISATION ---
print("\n[1] Entraînement du modèle SANS régularisation...")
model_no_reg = keras.Sequential([
    keras.layers.Dense(512, activation='relu', input_shape=(784,)),
    keras.layers.Dense(10, activation='softmax')
])

model_no_reg.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_no_reg = model_no_reg.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_val, y_val),
    verbose=0
)

print(f"Sans régularisation - Val Accuracy finale: {history_no_reg.history['val_accuracy'][-1]:.4f}")

# --- MODÈLE 2: AVEC RÉGULARISATION (L2 + Dropout) ---
print("\n[2] Entraînement du modèle AVEC régularisation (L2 + Dropout)...")
model_with_reg = keras.Sequential([
    keras.layers.Dense(
        512, 
        activation='relu', 
        input_shape=(784,),
        kernel_regularizer=keras.regularizers.l2(0.001)  # L2 regularization
    ),
    keras.layers.Dropout(0.3),  # Dropout après la couche cachée
    keras.layers.Dense(10, activation='softmax')
])

model_with_reg.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_with_reg = model_with_reg.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_val, y_val),
    verbose=0
)

print(f"Avec régularisation - Val Accuracy finale: {history_with_reg.history['val_accuracy'][-1]:.4f}")

# --- ÉVALUATION SUR LE TEST SET ---
test_loss_no_reg, test_acc_no_reg = model_no_reg.evaluate(x_test, y_test, verbose=0)
test_loss_with_reg, test_acc_with_reg = model_with_reg.evaluate(x_test, y_test, verbose=0)

print("\n" + "="*60)
print("RÉSULTATS FINAUX")
print("="*60)
print(f"SANS régularisation - Test Accuracy: {test_acc_no_reg:.4f}")
print(f"AVEC régularisation - Test Accuracy: {test_acc_with_reg:.4f}")
print(f"Amélioration: {(test_acc_with_reg - test_acc_no_reg)*100:+.2f}%")

# --- VISUALISATION ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss - Sans régularisation
axes[0, 0].plot(history_no_reg.history['loss'], label='Training', linewidth=2)
axes[0, 0].plot(history_no_reg.history['val_loss'], label='Validation', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Loss - SANS Régularisation')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss - Avec régularisation
axes[0, 1].plot(history_with_reg.history['loss'], label='Training', linewidth=2)
axes[0, 1].plot(history_with_reg.history['val_loss'], label='Validation', linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].set_title('Loss - AVEC Régularisation (L2 + Dropout)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Accuracy - Sans régularisation
axes[1, 0].plot(history_no_reg.history['accuracy'], label='Training', linewidth=2)
axes[1, 0].plot(history_no_reg.history['val_accuracy'], label='Validation', linewidth=2)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Accuracy - SANS Régularisation')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Accuracy - Avec régularisation
axes[1, 1].plot(history_with_reg.history['accuracy'], label='Training', linewidth=2)
axes[1, 1].plot(history_with_reg.history['val_accuracy'], label='Validation', linewidth=2)
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Accuracy - AVEC Régularisation (L2 + Dropout)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exercice2_regularization_comparison.png', dpi=300)
plt.show()

print("\n📊 Graphique sauvegardé: exercice2_regularization_comparison.png")