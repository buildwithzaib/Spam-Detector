
# Import Pandas to work with our SMS dataset and perform data analysis.
import pandas as pd
import matplotlib.pyplot as plt



# Load the SMS Spam Collection dataset from the dataset folder.
dataset = pd.read_csv(
    'dataset/SMSSpamCollection',
    sep='\t',                 # Each record contains two values separated by a tab.
    header=None,              # The original dataset does not have column names.
    names=['label', 'message']  # Assign meaningful names to both columns.
)


# Display the first five messages to get a quick look at our dataset.
print(dataset.head())


# Check how many SMS messages are available in the dataset.
print("Total records:", len(dataset))


# Count how many messages are spam and how many are legitimate (ham).
print(dataset['label'].value_counts())


# Display information about the dataset, including columns, data types, and missing values.
dataset.info()


# Check whether any values are missing from the dataset.
print(dataset.isnull().sum())


# Display the first SMS message from the dataset.
print(dataset["message"][0])


# Check the label of the first SMS (ham or spam).
print("Message Label:", dataset['label'][0])


# Display the label and message columns for the first five records.
print(dataset[["label", "message"]].head())


# Display five randomly selected messages from the dataset.
print(dataset.sample(5))


# Filter the dataset and display the first five spam messages.
print(dataset[dataset['label'] == 'spam'].head())


# Filter the dataset and display the first five legitimate (ham) messages.
print(dataset[dataset['label'] == 'ham'].head())


# Create a sample message to understand how Python calculates text length.
message = 'Hello'

# Count and display the total number of characters in the sample message.
print('Message Length:', len(message))


# Calculate and display the character count of the first SMS in our dataset.
print("First SMS Length:", len(dataset['message'][0]))


# Create a new column that stores the character length of every SMS message.
dataset['message_length'] = dataset['message'].apply(len)


# Display the label and calculated message length for the first five records.
print(dataset[["label", "message_length"]].head())


# Create a sample list of numbers to understand how average calculation works.
numbers = [10, 20, 30, 40, 50]


# Calculate and display the average length of all SMS messages.
print("Average Message length:", dataset['message_length'].mean())


# Group messages by their labels and calculate the average length for each group.
# This helps us compare the average length of ham and spam messages.
print(dataset.groupby('label')["message_length"].mean())


# Count the total number of ham and spam messages in the dataset.
print(dataset["label"].value_counts())
print("Matplotlib imported successfully!")

message_counts = dataset['label'].value_counts()
print(message_counts)

# This is for Graph visualization like in X and Y plane 

# bars = plt.bar(message_counts.index, message_counts.values, color=['blue', 'red'])
# plt.bar_label(bars)
# plt.title('Spam vs Ham Messages')
# plt.xlabel('Message Type')
# plt.ylabel("Number of Messages")

# this one is also graph but it it histogram graph representation code.
plt.grid(axis='y', linestyle='--',  alpha=0.7)
# plt.hist(dataset['message_length'], bins=30)
# plt.title("Distribution of SMS Messages length")
# plt.xlabel('Message length (Characters)')
# plt.ylabel('Number of Messages')


ham_messages = dataset[dataset['label'] == 'ham']
spam_messages = dataset[dataset['label'] == 'spam']

print(ham_messages.head())
print(spam_messages.head())


plt.hist(ham_messages['message_length'], bins=10, alpha=0.5,  label="Ham"),

plt.hist(spam_messages['message_length'], bins=10, alpha=0.5, label='Spam')

plt.title("Ham vs Spam Message length Distribution")
plt.xlabel('Message length (Characters)')
plt.ylabel('Number of Messages')

plt.legend()
plt.tight_layout()
plt.show()