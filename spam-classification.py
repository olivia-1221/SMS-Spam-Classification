# import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import classification_report

# Setting the display option to show the full message text in the data frame
pd.set_option("display.max_colwidth", None)

# Loading the data
data = pd.read_csv("spam.csv", encoding = "latin-1") # 5572 rows (each row is a message)

# Looking for NAs
# print(data.isna().sum()) # 0, 0, 5522, 5560, 5566
# This means that there are 50, 12, 6 NA values in the mystery columns (respectively)

# Renaming columns to be more descriptive
data = data.rename(columns = {"v1": "label", "v2": "message"})

# Combining the message columns into one column because they're continuations of the same message and replacing NAs with empty strings
data["message"] = (data["message"].fillna("") +
                   data["Unnamed: 2"].fillna("") +
                   data["Unnamed: 3"].fillna("") +
                   data["Unnamed: 4"].fillna(""))

# Stripping whitespace from the beginning and end of the text
data["message"] = data["message"].str.strip()

# Keeping the only two relevant columns
data = data[["label", "message"]]

# Creating the training and test data splits
X_train, X_test, y_train, y_test = train_test_split(data["message"], data["label"], test_size = 0.2, random_state = 42)

# Trying different predictive methods
model_1 = make_pipeline(CountVectorizer(), MultinomialNB(alpha = 1.0))
model_2 = make_pipeline(CountVectorizer(), LinearSVC(alpha = 1.0))
# NOTE: I excluded the 'stop_words = "english"' argument from TfidfVectorizer because it might remove important words (e.g., "not")
# NOTE: There's the zero-frequency problem: if a word appears in the test set that's not in the training set,
# the probability becomes zero. MultinomialNB handles this using Laplace smoothing, controlled by the alpha argument.
model_3 = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha = 1.0))
model_4 = make_pipeline(TfidfVectorizer(), LinearSVC(alpha = 1.0))

# Fitting the models to the training data
model_1.fit(X_train, y_train)
model_2.fit(X_train, y_train)
model_3.fit(X_train, y_train)
model_4.fit(X_train, y_train)

# Making predictions on the test set
predictions_1 = model_1.predict(X_test)
predictions_2 = model_2.predict(X_test)
predictions_3 = model_3.predict(X_test)
predictions_4 = model_4.predict(X_test)

# Evaluating the models by printing precision, recall, f1-score, and support for each class (spam and ham)
# TODO: extract only the Spam F1-score or Recall
print("Model 1 Classification Report:", classification_report(y_test, predictions_1), sep = "\n")
print("Model 2 Classification Report:", classification_report(y_test, predictions_2), sep = "\n")
print("Model 3 Classification Report:", classification_report(y_test, predictions_3), sep = "\n")
print("Model 4 Classification Report:", classification_report(y_test, predictions_4), sep = "\n")

# TODO: maybe replace raw links with a <URL> token
# TODO: understand the theory behind the models and the metrics used for evaluation
# TODO: try cross-validation instead of a single train-test split
# TODO: try different alpha values
# TODO: try different arguments in the vectorizers (e.g., n-grams, stop words, etc.) and in the classifiers
# TODO: track and visualize the metrics for the different models in a table

# Documentation on stop words: https://scikit-learn.org/stable/modules/feature_extraction.html#stop-words

# NOTE: There are clearly so many more different methods that I can try, such as Logistic Regression and Random Forests;
# however, I chose this particular subset of methods because they've already been proven to work well for spam classification.
