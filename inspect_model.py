from tensorflow import keras
from tensorflow.keras.utils import plot_model

# Load the model (change name if needed)
model = keras.models.load_model('crypto_lstm_model.h5')  # or 'model.keras'

# 🧱 Show model summary in the terminal
print("\n📋 MODEL SUMMARY:\n")
model.summary()

# 🧠 Save the architecture as a visual diagram
plot_model(model, to_file='model_structure.png', show_shapes=True, show_layer_names=True)
print("\n✅ Model architecture image saved as 'model_structure.png'\n")

# 🔍 Display layer weights information
print("🔎 LAYER WEIGHTS OVERVIEW:\n")
for layer in model.layers:
    print(f"🔹 Layer: {layer.name}")
    weights = layer.get_weights()
    if weights:
        print("  Weights shape:", [w.shape for w in weights])
    else:
        print("  (No trainable weights)")
    print("-" * 50)
