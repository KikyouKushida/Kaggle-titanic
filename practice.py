import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

n1 = train_data.shape[0]
n2 = test_data.shape[0]

# the following code fills the blanks of age and fare, using medium number

train_age = []

for i in range(0, n1):
    if pd.isna(train_data.iloc[i, 5]) == False:
        train_age.append(train_data.iloc[i, 5])
train_age.sort()

for i in range(0, n1):
    if pd.isna(train_data.iloc[i, 5]) == True:
        train_data.iloc[i, 5] = train_age[len(train_age) // 2]

test_age = []

for i in range(0, n2):
    if pd.isna(test_data.iloc[i, 4]) == False:
        test_age.append(test_data.iloc[i, 4])
test_age.sort()

for i in range(0, n2):
    if pd.isna(test_data.iloc[i, 4]) == True:
        test_data.iloc[i, 4] = test_age[len(test_age) // 2]

test_fare = []

for i in range(0, n2):
    if pd.isna(test_data.iloc[i, 8]) == False:
        test_fare.append(test_data.iloc[i, 8])
test_fare.sort()

for i in range(0, n2):
    if pd.isna(test_data.iloc[i, 8]) == True:
        test_data.iloc[i, 8] = test_fare[len(test_fare) // 2]

# turn sex(str) into male = 1 / female = 0

train_data["Sex_binary"] = train_data["Sex"].map({
    "male": 1,
    "female": 0
})

test_data["Sex_binary"] = test_data["Sex"].map({
    "male": 1,
    "female": 0
})

# choose the 6 six key variables for training

features = ["Pclass", "Sex_binary", "Age", "SibSp", "Parch", "Fare"]

X_full = train_data[features]
y_full = train_data["Survived"]

X_test = test_data[features]
passenger_id = test_data["PassengerId"].copy()

# categorize different variables by their types

numeric_features = ["Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Pclass", "Sex_binary"]

# build a transformer for each category, and then merge them all

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(drop="first"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Use logistic regression to train

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

clf.fit(X_full, y_full)

# Use the trained model to predict y_test from X_test

y_test = clf.predict(X_test)

# print the result to a .csv file

submission = pd.DataFrame({
    "PassengerId": passenger_id, 
    "Survived": y_test
})
submission.to_csv("submission.csv", index=False)

