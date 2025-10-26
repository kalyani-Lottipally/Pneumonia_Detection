import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

# --- Configuration ---
MODEL_PATH = "pneumonia_model.h5"
TEST_DATA_PATH = "chest_xray/test"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# --- 1. Load the Trained Model ---
print("Loading the trained model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# --- 2. Load the Test Data ---
# We only need to rescale the test images, no augmentation!
test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    TEST_DATA_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False  # Important: Do not shuffle test data
)

# --- 3. Evaluate the Model ---
print("\nEvaluating the model on the test dataset...")
results = model.evaluate(test_data)

# The results object contains the loss and the accuracy
loss = results[0]
accuracy = results[1]

print(f"\n--- Evaluation Complete ---")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("---------------------------")

# --- 4. Get Detailed Metrics (Precision & Recall) ---
# This gives more insight than just accuracy
print("\nCalculating detailed metrics (Precision, Recall)...")
predictions = model.predict(test_data)
# Convert probabilities to binary predictions (0 or 1)
predicted_classes = (predictions > 0.5).astype("int32")
true_classes = test_data.classes

# Ensure we have the right number of predictions and labels
assert len(predicted_classes) == len(true_classes), "Mismatch in number of predictions and labels!"

# Calculate metrics using TensorFlow
m = tf.keras.metrics
precision = m.Precision()(true_classes, predicted_classes).numpy()
recall = m.Recall()(true_classes, predicted_classes).numpy()
f1_score = 2 * (precision * recall) / (precision + recall)

print(f"Precision: {precision:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")
print(f"F1-Score: {f1_score:.4f}")
print("---------------------------")