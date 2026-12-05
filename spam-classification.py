# import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score
# from sklearn.metrics import classification_report

# NOTE: There are clearly so many more different methods that I can try (e.g., Random Forests);
# however, I chose this particular subset of methods because they've been proven to work well for spam classification based on my research.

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
model_1 = make_pipeline(CountVectorizer(), ComplementNB(alpha = 1.0))
model_2 = make_pipeline(CountVectorizer(), MultinomialNB(alpha = 1.0))
model_3 = make_pipeline(CountVectorizer(), LinearSVC())
model_4 = make_pipeline(TfidfVectorizer(), ComplementNB(alpha = 1.0))
model_5 = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha = 1.0))
model_6 = make_pipeline(TfidfVectorizer(), LinearSVC())
model_7 = make_pipeline(CountVectorizer(), LogisticRegression(max_iter = 1000))
model_8 = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter = 1000))

# NOTE: I excluded the 'stop_words = "english"' argument from TfidfVectorizer because it might remove important words (e.g., "not")
# NOTE: There's the zero-frequency problem: if a word appears in the test set that's not in the training set,
# the probability becomes zero. MultinomialNB handles this using Laplace smoothing, controlled by the alpha argument.

# Putting the trained models in a dictionary
models = {
    "BoW Complement NB": model_1,
    "BoW Multinomial NB": model_2,
    "BoW Linear SVM": model_3,
    "TD-IDF Complement NB": model_4,
    "TD-IDF Multinomial NB": model_5,
    "TD-IDF Linear SVM": model_6,
    "BoW Logistic Regression": model_7,
    "TD-IDF Logistic Regression": model_8
}

# Looping through the models to evaluate their performance on the test set
results = []
for name, model in models.items():
  # Fitting the models to the training data
  model.fit(X_train, y_train)
  # Making predictions on the test data
  y_pred = model.predict(X_test)
  # Appending the results to the results list
  # NOTE: precision is likely better for this situation because we want to minimize false positives
  # (i.e., labeling a legitimate message as spam)
  results.append({
      "Model": name,
      "Precision": precision_score(y_test, y_pred, average = "weighted"),
      "Recall": recall_score(y_test, y_pred, average = "weighted"),
      "F1 Score": f1_score(y_test, y_pred, average = "weighted")
  })

# Sorting the results by F1 Score in descending order and printing them
results = pd.DataFrame(results).sort_values(by = "F1 Score", ascending = False)
print(results.to_string(index = False))

# Plotting the results
# results.plot(x = "Model",
#              y = ["Precision", "F1 Score"],
#              kind = "bar",
#              figsize = (10, 5),
#              rot = 45,
#              ylim = (0, 1.05))

# Adding a title, labels, grid, and adjusting layout
# plt.title("Precision vs. F1 Score Across Models")
# plt.ylabel("Score")
# plt.grid(axis = "y", linestyle = "--", alpha = 0.7)
# plt.tight_layout()
# plt.show()

# TODO: maybe replace raw links with a <URL> token
# TODO: understand the theory behind the models and the metrics
# TODO: do different feature engineering (e.g., n-grams, embeddings, etc.)
# TODO: try cross-validation instead of a single train-test split
# TODO: try different arguments in the classifiers (e.g., alpha, C, etc.)
# TODO: track and visualize the metrics for the different models in a table

# Documentation on stop words: https://scikit-learn.org/stable/modules/feature_extraction.html#stop-words
