import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train["TEXT"])
y_train = train["LABEL"]

model = LogisticRegression()
model.fit(X_train, y_train)

X_test = vectorizer.transform(test["TEXT"])
predictions = model.predict(X_test)

submission = pd.DataFrame({
    "ID": test["ID"],
    "LABEL": predictions
})
submission.to_csv("submission.csv", index=False)

print("Arquivo 'submission.csv' gerado com sucesso!")
print(submission)
