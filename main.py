
# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

# Import Pandas to load and analyze the SMS dataset.
import pandas as pd
import joblib


# Import Matplotlib to create graphs and visualizations.
import matplotlib.pyplot as plt

# Import CountVectorizer to convert text into numerical features.
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report


# Import string to access punctuation characters.
import string


model = MultinomialNB()

# ============================================================
# 2. LOAD THE DATASET
# ============================================================

# Load the SMS Spam Collection dataset.
dataset = pd.read_csv(
    'dataset/SMSSpamCollection',
    sep='\t',                  # Separate columns using a tab.
    header=None,               # The original dataset has no column headers.
    names=['label', 'message'] # Assign names to the two columns.
)


# ============================================================
# 3. BASIC DATASET EXPLORATION
# ============================================================

# Display the first five records.
print(dataset.head())

# Display the total number of SMS messages.
print("Total records:", len(dataset))

# Count the number of ham and spam messages.
print(dataset['label'].value_counts())

# Display dataset information, including columns and data types.
dataset.info()

# Check for missing values in each column.
print(dataset.isnull().sum())

# Display the first SMS message.
print("First Message:", dataset['message'][0])

# Display the label of the first SMS.
print("Message Label:", dataset['label'][0])

# Display the label and message columns.
print(dataset[['label', 'message']].head())

# Display five randomly selected messages.
print(dataset.sample(5))


# ============================================================
# 4. MESSAGE LENGTH ANALYSIS
# ============================================================

# Create a new column containing the character length of every SMS.
dataset['message_length'] = dataset['message'].apply(len)

# Display the label and message length of the first five records.
print(dataset[['label', 'message_length']].head())

# Calculate the average length of all SMS messages.
print("Average Message Length:", dataset['message_length'].mean())

# Group messages by their labels and calculate their average lengths.
print(dataset.groupby('label')['message_length'].mean())

# Count the total number of ham and spam messages.
print(dataset['label'].value_counts())


# ============================================================
# 5. FILTER HAM AND SPAM MESSAGES
# ============================================================

# Filter the dataset to get only spam messages.
spam_messages = dataset[dataset['label'] == 'spam']

# Filter the dataset to get only legitimate (ham) messages.
ham_messages = dataset[dataset['label'] == 'ham']

# Display the first five spam messages.
print(spam_messages.head())

# Display the first five ham messages.
print(ham_messages.head())


# ============================================================
# 6. DATA VISUALIZATION
# ============================================================

# Count the number of messages in each category.
message_counts = dataset['label'].value_counts()

# Display the message counts.
print(message_counts)

# Create a bar chart to compare ham and spam messages.
plt.figure()

bars = plt.bar(
    message_counts.index,
    message_counts.values,
    color=['blue', 'red']
)

# Display the exact number above each bar.
plt.bar_label(bars)

# Add a title and labels to the bar chart.
plt.title('Spam vs Ham Messages')
plt.xlabel('Message Type')
plt.ylabel('Number of Messages')

# Add horizontal grid lines.
plt.grid(axis='y', linestyle='--', alpha=0.7)


# Create a histogram showing the distribution of all SMS lengths.
plt.figure()

plt.hist(dataset['message_length'], bins=30)

# Add a title and axis labels.
plt.title("Distribution of SMS Message Length")
plt.xlabel('Message Length (Characters)')
plt.ylabel('Number of Messages')


# Create a histogram to compare ham and spam message lengths.
plt.figure()

# Display the distribution of ham message lengths.
plt.hist(
    ham_messages['message_length'],
    bins=10,
    alpha=0.5,
    label='Ham'
)

# Display the distribution of spam message lengths.
plt.hist(
    spam_messages['message_length'],
    bins=10,
    alpha=0.5,
    label='Spam'
)

# Add a title and axis labels.
plt.title("Ham vs Spam Message Length Distribution")
plt.xlabel('Message Length (Characters)')
plt.ylabel('Number of Messages')

# Display the labels of both histograms.
plt.legend()

# Adjust graph layouts and display all graphs.
plt.tight_layout()
plt.show()


# ============================================================
# 7. TEXT PREPROCESSING
# ============================================================

# Create a sample message to test the replace() method.
message = 'Hello!!!'

# Remove exclamation marks from the sample message.
clean_message = message.replace("!", "")

# Display the cleaned sample message.
print(clean_message)


# Define a reusable function to clean SMS messages.
def clean_text(message):

    # Convert all characters to lowercase.
    message = message.lower()

    # Remove whitespace from the beginning and end.
    message = message.strip()

    # Remove extra spaces between words.
    message = " ".join(message.split())

    # Create an empty string to store the cleaned message.
    clean_message = ""

    # Loop through every character in the message.
    for char in message:

        # Check whether the character is not punctuation.
        if char not in string.punctuation:

            # Add the character to the cleaned message.
            clean_message += char

    # Return the final cleaned message.
    return clean_message


# Test the clean_text() function.
result = clean_text("  FREE MONEY!!!  ")

# Display the cleaned result.
print("Cleaned Sample:", result)


# Apply the cleaning function to every SMS message.
# Store the cleaned messages in a new column.
dataset['clean_message'] = dataset['message'].apply(clean_text)

# Display original and cleaned messages side by side.
print(dataset[['message', 'clean_message']].head())


# ============================================================
# 8. BAG OF WORDS (TEXT TO NUMERICAL FEATURES)
# ============================================================

# Create a CountVectorizer object.
vectorizer = CountVectorizer()

# Create sample messages to understand Bag of Words.
sample_messages = [
    'free money',
    'free cash',
    'money cash'
]

# Learn the vocabulary and convert sample messages into numbers.
sample_X = vectorizer.fit_transform(sample_messages)

# Display the vocabulary created from the sample messages.
print("Sample Vocabulary:", vectorizer.get_feature_names_out())

# Display the numerical feature matrix of sample messages.
print("Sample Feature Matrix:")
print(sample_X.toarray())


# ============================================================
# 9. PREPARE FEATURES (X) AND LABELS (y)
# ============================================================

X = dataset['clean_message']
y = dataset['label']

#Train-test Split

X_train, X_test, y_train, y_test = train_test_split (
    X,
    y,
    test_size= 0.2,
    random_state=42,
    stratify=y,
)



# Display the shape of the feature matrix.
print("Raw Messages Shape:", X.shape)

# Display the shape of the labels.
print("Labels Shape:", y.shape)

# Display the first five labels.
print(y.head())

# Convert training SMS text into numerical features.
X_train = vectorizer.fit_transform(X_train)

# Convert testing SMS text using the training vocabulary.
X_test = vectorizer.transform(X_test)

print('Numerical X_train Shape:', X_train.shape)
print("Numerical X_test Shape:", X_test.shape)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)



model.fit(X_train, y_train)
print("Model training completed successfully!")

y_pred = model.predict(X_test)
print('Prediction:', y_pred[:10])
print("Actual labels:", y_test.iloc[:10].values)


accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, '%')

cm = confusion_matrix(y_test, y_pred)
print("Confussion Matrix")
print(cm)

precision = precision_score(y_test, y_pred, pos_label='spam')
print('Model Precision:', precision * 100, "%")

recall = recall_score(y_test, y_pred, pos_label='spam')
print("Model Recall:", recall * 100, "%")

f1 = f1_score(y_test, y_pred, pos_label='spam')
print("Model F1-Score:", f1 * 100, "%")

print('\nClassification Report:')
print(classification_report(y_test, y_pred))


joblib.dump(model, 'models/spam_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print('Model and Vectorizer saved successfully!')