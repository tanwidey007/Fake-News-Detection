# import pandas as pd
# import numpy as np
# import seaborn as sns
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report
# import re
# import string
#
#
# # Load datasets
# data_fake = pd.read_csv('Fake.csv')
# data_true = pd.read_csv('True.csv')
#
# # Add class labels
# data_fake["class"] = 0
# data_true["class"] = 1
#
# # Save last 10 rows for manual testing
# data_fake_manual_testing = data_fake.tail(10).copy()
# data_true_manual_testing = data_true.tail(10).copy()
#
# # Drop last 10 rows from main datasets
# data_fake = data_fake.iloc[:-10]
# data_true = data_true.iloc[:-10]
#
# # Correct manual testing labels
# data_fake_manual_testing["class"] = 0
# data_true_manual_testing["class"] = 1
#
# # Combine datasets
# data_merge = pd.concat([data_fake, data_true], axis=0)
#
# # Drop unnecessary columns (keep 'text' for model input)
# data = data_merge.drop(['title', 'subject', 'date'], axis=1)
#
# # Check for missing values
# print("Missing values:\n", data.isnull().sum())
#
# # Shuffle the data
# data = data.sample(frac=1).reset_index(drop=True)
#
# # Text cleaning function
# def wordopt(text):
#     text = text.lower()
#     text = re.sub(r'\[.*?\]', '', text)
#     text = re.sub(r"\W", " ", text)
#     text = re.sub(r'https?://\S+|www\.\S+', '', text)
#     text = re.sub(r'<.*?>+', '', text)
#     text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
#     text = re.sub(r'\n', '', text)
#     text = re.sub(r'\w*\d\w*', '', text)
#     return text
#
# # Apply cleaning to text
# data['text'] = data['text'].apply(wordopt)
#
# # Feature and target
# x = data['text']
# y = data['class']
#
# # Split data
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)
#
# # Vectorization
# from sklearn.feature_extraction.text import TfidfVectorizer
# vectorization = TfidfVectorizer()
# xv_train = vectorization.fit_transform(x_train)
# xv_test = vectorization.transform(x_test)
#
# # Logistic Regression
# from sklearn.linear_model import LogisticRegression
# LR = LogisticRegression()
# LR.fit(xv_train, y_train)
# pred_lr = LR.predict(xv_test)
# print("Logistic Regression Accuracy:", LR.score(xv_test, y_test))
# print(classification_report(y_test, pred_lr))
#
# # Decision Tree
# from sklearn.tree import DecisionTreeClassifier
# DT = DecisionTreeClassifier()
# DT.fit(xv_train, y_train)
# pred_dt = DT.predict(xv_test)
# print("Decision Tree Accuracy:", DT.score(xv_test, y_test))
# print(classification_report(y_test, pred_dt))
#
# # Gradient Boosting
# from sklearn.ensemble import GradientBoostingClassifier
# GB = GradientBoostingClassifier(random_state=0)
# GB.fit(xv_train, y_train)
# pred_gb = GB.predict(xv_test)
# print("Gradient Boosting Accuracy:", GB.score(xv_test, y_test))
# print(classification_report(y_test, pred_gb))
#
# # Random Forest
# from sklearn.ensemble import RandomForestClassifier
# RF = RandomForestClassifier(random_state=0)
# RF.fit(xv_train, y_train)
# pred_rf = RF.predict(xv_test)
# print("Random Forest Accuracy:", RF.score(xv_test, y_test))
# print(classification_report(y_test, pred_rf))
#
# # Label output function
# def output_label(n):
#     return "Not a fake news" if n == 1 else "Fake News"
#
# # Manual testing function
# def manual_testing(news):
#     testing_news = {"text": [news]}
#     new_def_test = pd.DataFrame(testing_news)
#     new_def_test["text"] = new_def_test["text"].apply(wordopt)
#     new_x_test = new_def_test["text"]
#     new_xv_test = vectorization.transform(new_x_test)
#
#     pred_LR = LR.predict(new_xv_test)
#     pred_DT = DT.predict(new_xv_test)
#     pred_GB = GB.predict(new_xv_test)
#     pred_RF = RF.predict(new_xv_test)
#
#     print("\nManual Testing Results:")
#     print("Logistic Regression Prediction:", output_label(pred_LR[0]))
#     print("Decision Tree Prediction:", output_label(pred_DT[0]))
#     print("Gradient Boosting Prediction:", output_label(pred_GB[0]))
#     print("Random Forest Prediction:", output_label(pred_RF[0]))
#
# # Take user input for testing
# news = input("\nEnter the news content to test: ")
# manual_testing(news)



import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import re
import string
import swifter
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier


data_fake = pd.read_csv('Fake.csv')
data_true = pd.read_csv('True.csv')


data_fake["class"] = 0
data_true["class"] = 1


data_fake_manual_testing = data_fake.tail(10).copy()
data_true_manual_testing = data_true.tail(10).copy()


data_fake = data_fake.iloc[:-10]
data_true = data_true.iloc[:-10]


data = pd.concat([data_fake, data_true], axis=0)
data = data.sample(frac=1).reset_index(drop=True)


data = data.drop(['title', 'subject', 'date'], axis=1)


def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


DEV_MODE = False  # Set to True for faster testing
if DEV_MODE:
    data = data.sample(n=5000, random_state=42)


print("Cleaning text...")
start = time.time()
data['text'] = data['text'].swifter.apply(wordopt)
print(f"Text cleaned in {time.time() - start:.2f} seconds")


x = data['text']
y = data['class']


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)


vectorization = TfidfVectorizer(max_features=5000, stop_words='english')
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)




print("\nTraining Logistic Regression...")
LR = LogisticRegression()
LR.fit(xv_train, y_train)
pred_lr = LR.predict(xv_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, pred_lr))
print(classification_report(y_test, pred_lr))


print("\nTraining Multinomial Naive Bayes...")
NB = MultinomialNB()
NB.fit(xv_train, y_train)
pred_nb = NB.predict(xv_test)
print("Naive Bayes Accuracy:", accuracy_score(y_test, pred_nb))
print(classification_report(y_test, pred_nb))


print("\nTraining Decision Tree...")
DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)
pred_dt = DT.predict(xv_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, pred_dt))
print(classification_report(y_test, pred_dt))


print("\nTraining Gradient Boosting...")
GB = GradientBoostingClassifier(random_state=0)
GB.fit(xv_train, y_train)
pred_gb = GB.predict(xv_test)
print("Gradient Boosting Accuracy:", accuracy_score(y_test, pred_gb))
print(classification_report(y_test, pred_gb))


print("\nTraining Random Forest...")
RF = RandomForestClassifier(random_state=0, n_jobs=-1)
RF.fit(xv_train, y_train)
pred_rf = RF.predict(xv_test)
print("Random Forest Accuracy:", accuracy_score(y_test, pred_rf))
print(classification_report(y_test, pred_rf))



def output_label(n):
    return "Not Fake. It is true news" if n == 1 else "Fake News"

def manual_testing(news):
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_xv_test = vectorization.transform(new_def_test["text"])

    print("\nManual Testing Predictions:")
    print("Logistic Regression:", output_label(LR.predict(new_xv_test)[0]))
    print("Naive Bayes:", output_label(NB.predict(new_xv_test)[0]))
    print("Decision Tree:", output_label(DT.predict(new_xv_test)[0]))
    print("Gradient Boosting:", output_label(GB.predict(new_xv_test)[0]))
    print("Random Forest:", output_label(RF.predict(new_xv_test)[0]))


news_input = input("\nEnter the news content to test: ")
manual_testing(news_input)