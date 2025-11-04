import numpy as np
import tensorflow as tf
from tensorflow import keras
import mlflow
import mlflow.keras
import matplotlib.pyplot as plt

# Configuration MLflow
mlflow.set_experiment("TP2_Optimizer_Comparison")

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

# Définition des optimiseurs à tester
optimizers = {
    'SGD_with_momentum': keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': keras.optimizers.RMSprop(learning_rate=0.001),
    'Adam': keras.optimizers.Adam(learning_rate=0.001)
}

# Stockage des résultats pour comparaison
results = {}

print("="*70)
print("COMPARAISON DES OPTIMISEURS")
print("="*70)

# Boucle d'entraînement pour chaque optimiseur
for opt_name, optimizer in optimizers.items():
    print(f"\n{'='*70}")
    print(f"Entraînement avec {opt_name}")
    print(f"{'='*70}")
    
    with mlflow.start_run(run_name=f"Optimizer_{opt_name}"):
        # Création du modèle (avec régularisation)
        model = keras.Sequential([
            keras.layers.Dense(
                512, 
                activation='relu', 
                input_shape=(784,),
                kernel_regularizer=keras.regularizers.l2(0.001)
            ),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(10, activation='softmax')
        ])
        
        # Compilation avec l'optimiseur actuel
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Entraînement
        history = model.fit(
            x_train, y_train,
            epochs=15,
            batch_size=128,
            validation_data=(x_val, y_val),
            verbose=0
        )
        
        # Évaluation sur le test set
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        
        # Log des paramètres dans MLflow
        mlflow.log_param("optimizer", opt_name)
        mlflow.log_param("epochs", 15)
        mlflow.log_param("batch_size", 128)
        mlflow.log_param("learning_rate", optimizer.learning_rate.numpy())
        
        # Log des métriques finales
        mlflow.log_metric("final_train_accuracy", history.history['accuracy'][-1])
        mlflow.log_metric("final_val_accuracy", history.history['val_accuracy'][-1])
        mlflow.log_metric("final_test_accuracy", test_acc)
        mlflow.log_metric("final_train_loss", history.history['loss'][-1])
        mlflow.log_metric("final_val_loss", history.history['val_loss'][-1])
        mlflow.log_metric("final_test_loss", test_loss)
        
        # Log des courbes d'apprentissage
        for epoch in range(len(history.history['loss'])):
            mlflow.log_metric("train_loss", history.history['loss'][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history['val_loss'][epoch], step=epoch)
            mlflow.log_metric("train_accuracy", history.history['accuracy'][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history['val_accuracy'][epoch], step=epoch)
        
        # Sauvegarde du modèle
        mlflow.keras.log_model(model, f"model_{opt_name}")
        
        # Stockage des résultats pour visualisation
        results[opt_name] = {
            'history': history.history,
            'test_acc': test_acc,
            'test_loss': test_loss
        }
        
        print(f"✅ {opt_name} - Test Accuracy: {test_acc:.4f}")

# Affichage du tableau comparatif
print("\n" + "="*70)
print("RÉSULTATS COMPARATIFS")
print("="*70)
print(f"{'Optimiseur':<20} {'Test Accuracy':<15} {'Val Accuracy':<15}")
print("-"*70)
for opt_name, result in results.items():
    val_acc = result['history']['val_accuracy'][-1]
    test_acc = result['test_acc']
    print(f"{opt_name:<20} {test_acc:<15.4f} {val_acc:<15.4f}")

# Visualisation comparative
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

colors = {'SGD_with_momentum': 'blue', 'RMSprop': 'green', 'Adam': 'red'}

# Loss - Training
for opt_name, result in results.items():
    axes[0, 0].plot(result['history']['loss'], 
                    label=opt_name, 
                    color=colors[opt_name], 
                    linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss - Validation
for opt_name, result in results.items():
    axes[0, 1].plot(result['history']['val_loss'], 
                    label=opt_name, 
                    color=colors[opt_name], 
                    linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].set_title('Validation Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Accuracy - Training
for opt_name, result in results.items():
    axes[1, 0].plot(result['history']['accuracy'], 
                    label=opt_name, 
                    color=colors[opt_name], 
                    linewidth=2)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Training Accuracy')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Accuracy - Validation
for opt_name, result in results.items():
    axes[1, 1].plot(result['history']['val_accuracy'], 
                    label=opt_name, 
                    color=colors[opt_name], 
                    linewidth=2)
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Validation Accuracy')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exercice3_optimizer_comparison.png', dpi=300)
plt.show()

print("\n📊 Graphique sauvegardé: exercice3_optimizer_comparison.png")
print("📁 Pour voir les résultats MLflow, exécutez: mlflow ui")
print("   Puis ouvrez http://localhost:5000 dans votre navigateur")