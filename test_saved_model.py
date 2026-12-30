import joblib

# Load saved model
model = joblib.load('models/spam_model.pkl')

# Load saved vectorizer
vectorizer = joblib.load('models/vectorizer.pkl')

print("Model and Vectorizer loaded successfully!")



# Multiple SMS messages
new_messages = [
    "Congratulations! You won a free cash prize.",
    "Hey, how are you? Are you coming today?",
    "URGENT! You have won a FREE mobile phone.",
    "I will meet you at 5 PM.",
    "Claim your free reward now. Click here!",
    "Don't forget to bring your books tomorrow."
]

# Convert messages into numerical features
message_vectors = vectorizer.transform(new_messages)

# Predict messages
predictions = model.predict(message_vectors)

# Display results
for message, prediction in zip(new_messages, predictions):
    print("Message:", message)
    print("Prediction:", prediction)
    print("------------------------------")