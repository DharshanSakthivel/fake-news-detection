import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import re
import string

# Import necessary NLP libraries
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE

# Download stopwords if not already done
import nltk
nltk.download('stopwords')
nltk.download('wordnet')

# Load the datasets
df_fake = pd.read_csv("Fake.csv")
df_true = pd.read_csv("True.csv")

# Labeling the datasets
df_fake["class"] = 0
df_true["class"] = 1

# Remove last 10 rows for manual testing later
df_fake_manual_testing = df_fake.tail(10)
df_true_manual_testing = df_true.tail(10)
df_fake = df_fake.iloc[:-10]
df_true = df_true.iloc[:-10]

# Combine the datasets
df_merge = pd.concat([df_fake, df_true], axis=0)
df = df_merge.drop(["title", "subject", "date"], axis=1)

# Shuffle the dataset
df = df.sample(frac=1).reset_index(drop=True)

# Text preprocessing function
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W", " ", text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    text = ' '.join([lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words])
    return text

# Apply text preprocessing
df["text"] = df["text"].apply(wordopt)

# Split data
x = df["text"]
y = df["class"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# Vectorization
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# Logistic Regression
LR = LogisticRegression()
LR.fit(xv_train, y_train)
pred_lr = LR.predict(xv_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, pred_lr))
print(classification_report(y_test, pred_lr))

# RandomForest with Hyperparameter Tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

RFC = RandomForestClassifier(random_state=0)
grid_search_rfc = GridSearchCV(estimator=RFC, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
grid_search_rfc.fit(xv_train, y_train)

best_rfc = grid_search_rfc.best_estimator_
pred_best_rfc = best_rfc.predict(xv_test)
print("Best Random Forest Accuracy:", accuracy_score(y_test, pred_best_rfc))
print(classification_report(y_test, pred_best_rfc))

# Gradient Boosting
GBC = GradientBoostingClassifier(random_state=0)
GBC.fit(xv_train, y_train)
pred_gbc = GBC.predict(xv_test)
print("Gradient Boosting Accuracy:", accuracy_score(y_test, pred_gbc))
print(classification_report(y_test, pred_gbc))

# Voting Classifier (Combining Models)
voting_clf = VotingClassifier(estimators=[('lr', LR), ('rfc', best_rfc), ('gbc', GBC)], voting='hard')
voting_clf.fit(xv_train, y_train)

voting_pred = voting_clf.predict(xv_test)
print("Voting Classifier Accuracy:", accuracy_score(y_test, voting_pred))
print(classification_report(y_test, voting_pred))

# Manual Testing Function with Fake News/Not Fake News Output
def output_label(n):
    return "Fake News" if n == 0 else "Not A Fake News"

def manual_testing(news):
    test_news = {"text": [news]}
    new_def_test = pd.DataFrame(test_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    new_xv_test = vectorization.transform(new_x_test)

    # Predictions from all models
    pred_lr = LR.predict(new_xv_test)
    pred_rfc = best_rfc.predict(new_xv_test)
    pred_gbc = GBC.predict(new_xv_test)
    pred_voting = voting_clf.predict(new_xv_test)

    # Output predictions from each model
    print(f"\nLR Prediction: {output_label(pred_lr[0])}")
    print(f"RFC Prediction: {output_label(pred_rfc[0])}")
    print(f"GBC Prediction: {output_label(pred_gbc[0])}")
    print(f"Voting Classifier Prediction: {output_label(pred_voting[0])}")

# Input news to test
news = str(input("Enter a news headline: "))
manual_testing(news)