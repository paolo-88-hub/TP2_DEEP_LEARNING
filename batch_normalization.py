import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import time

# Chargement et préparation des données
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

print("="*70)
print("COMPARAISON: SANS vs AVEC BATCH NORMALIZATION")
print("="*70)

# --- MODÈLE 1: SANS BATCH NORMALIZATION ---
print("\n[1] Entraînement SANS Batch Normalization...")
model_no_bn = keras.Sequential([
    keras.layers.Dense(
        512, 
        activation='relu', 
        input_shape=(784,),
        kernel_regularizer=keras.regularizers.l2(0.001)
    ),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation='softmax')
])

model_no_bn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

start_time = time.time()
history_no_bn = model_no_bn.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_val, y_val),
    verbose=0
)
time_no_bn = time.time() - start_time

test_loss_no_bn, test_acc_no_bn = model_no_bn.evaluate(x_test, y_test, verbose=0)
print(f"    Temps d'entraînement: {time_no_bn:.2f}s")
print(f"    Test Accuracy: {test_acc_no_bn:.4f}")

# --- MODÈLE 2: AVEC BATCH NORMALIZATION ---
print("\n[2] Entraînement AVEC Batch Normalization...")
model_with_bn = keras.Sequential([
    keras.layers.Dense(
        512, 
        activation='relu', 
        input_shape=(784,),
        kernel_regularizer=keras.regularizers.l2(0.001)
    ),
    keras.layers.BatchNormalization(), # Batch Normalization ajoutée ici
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation='softmax')
])

model_with_bn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

start_time = time.time()
history_with_bn = model_with_bn.fit(
    x_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_val, y_val),
    verbose=0
)
time_with_bn = time.time() - start_time

test_loss_with_bn, test_acc_with_bn = model_with_bn.evaluate(x_test, y_test, verbose=0)
print(f"    Temps d'entraînement: {time_with_bn:.2f}s")
print(f"    Test Accuracy: {test_acc_with_bn:.4f}")

# --- RÉSULTATS ---
print("\n" + "="*70)
print("RÉSULTATS COMPARATIFS")
print("="*70)
print(f"{'Métrique':<30} {'Sans BN':<20} {'Avec BN':<20}")
print("-"*70)
# CORRECTION Sûre : Utilisation de guillemets doubles (") pour la f-string
print(f"Temps d\'entraînement (s):<30 {time_no_bn:<20.2f} {time_with_bn:<20.2f}")
print(f"{'Test Accuracy':<30} {test_acc_no_bn:<20.4f} {test_acc_with_bn:<20.4f}")
print(f"{'Val Accuracy finale':<30} {history_no_bn.history['val_accuracy'][-1]:<20.4f} {history_with_bn.history['val_accuracy'][-1]:<20.4f}")
print(f"{'Val Loss finale':<30} {history_no_bn.history['val_loss'][-1]:<20.4f} {history_with_bn.history['val_loss'][-1]:<20.4f}")

# Analyse de la vitesse de convergence
# On cherche à quelle epoch chaque modèle atteint 95% de val_accuracy
def find_convergence_epoch(history, threshold=0.95):
    val_acc = history.history['val_accuracy']
    for epoch, acc in enumerate(val_acc):
        if acc >= threshold:
            return epoch + 1
    return None

epoch_no_bn = find_convergence_epoch(history_no_bn)
epoch_with_bn = find_convergence_epoch(history_with_bn)

print(f"\n📊 Vitesse de convergence (atteindre 95% val_accuracy):")
if epoch_no_bn:
    print(f"    Sans BN: Epoch {epoch_no_bn}")
else:
    print(f"    Sans BN: N'a pas atteint 95%")
    
if epoch_with_bn:
    print(f"    Avec BN: Epoch {epoch_with_bn}")
else:
    print(f"    Avec BN: N'a pas atteint 95%")

if epoch_no_bn and epoch_with_bn:
    improvement = ((epoch_no_bn - epoch_with_bn) / epoch_no_bn) * 100
    print(f"    ⚡ Accélération: {improvement:.1f}% plus rapide avec BN")

# --- VISUALISATION ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss - Sans BN
axes[0, 0].plot(history_no_bn.history['loss'], label='Training', linewidth=2, color='blue')
axes[0, 0].plot(history_no_bn.history['val_loss'], label='Validation', linewidth=2, color='orange')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Loss - SANS Batch Normalization')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss - Avec BN
axes[0, 1].plot(history_with_bn.history['loss'], label='Training', linewidth=2, color='blue')
axes[0, 1].plot(history_with_bn.history['val_loss'], label='Validation', linewidth=2, color='orange')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].set_title('Loss - AVEC Batch Normalization')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Accuracy - Sans BN
axes[1, 0].plot(history_no_bn.history['accuracy'], label='Training', linewidth=2, color='blue')
axes[1, 0].plot(history_no_bn.history['val_accuracy'], label='Validation', linewidth=2, color='orange')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Accuracy - SANS Batch Normalization')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Accuracy - Avec BN
axes[1, 1].plot(history_with_bn.history['accuracy'], label='Training', linewidth=2, color='blue')
axes[1, 1].plot(history_with_bn.history['val_accuracy'], label='Validation', linewidth=2, color='orange')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Accuracy - AVEC Batch Normalization')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exercice4_batch_normalization.png', dpi=300)
plt.show()

print("\n📊 Graphique sauvegardé: exercice4_batch_normalization.png")

# Visualisation de la convergence comparative
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history_no_bn.history['val_loss'], label='Sans BN', linewidth=2, color='red')
plt.plot(history_with_bn.history['val_loss'], label='Avec BN', linewidth=2, color='green')
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.title('Comparaison de la Convergence - Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history_no_bn.history['val_accuracy'], label='Sans BN', linewidth=2, color='red')
plt.plot(history_with_bn.history['val_accuracy'], label='Avec BN', linewidth=2, color='green')
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.title('Comparaison de la Convergence - Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exercice4_convergence_comparison.png', dpi=300)
plt.show()

print("📊 Graphique sauvegardé: exercice4_convergence_comparison.png")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
print("✅ La Batch Normalization:")
print("    1. Accélère la convergence (moins d'epochs pour atteindre de bonnes performances)")
print("    2. Stabilise l'entraînement (courbes plus lisses)")
print("    3. Peut améliorer la précision finale")
print("    4. Agit comme une régularisation légère")