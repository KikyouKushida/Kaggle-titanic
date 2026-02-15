import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

# print(train_data.head())      # 看前 5 行
# print(train_data.shape)       # (行数, 列数)
# print(train_data.columns)     # 列名
# # print(df.dtypes)      # 每一列的数据类型

# print(test_data.head())      # 看前 5 行
# print(test_data.shape)       # (行数, 列数)
# print(test_data.columns)     # 列名

# for i in range(0, 12):
#     NaN_num = 0
#     for j in range(0, train_data.shape[0]):
#         if pd.isna(train_data.iloc[j, i]):
#             NaN_num += 1
#     print(train_data.columns[i], " ", 100.0 * NaN_num / train_data.shape[0])

# print(" ")

# for i in range(0, 11):
#     NaN_num = 0
#     for j in range(0, test_data.shape[0]):
#         if pd.isna(test_data.iloc[j, i]):
#             NaN_num += 1
#     print(test_data.columns[i], " ", 100.0 * NaN_num / test_data.shape[0])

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

# select 80% from train_data to be the place where training is executed, 
# and the rest to be validation set. 
# also ensure the variable "Survived" is evenly distributed.

features = ["Pclass", "Sex_binary", "Age", "SibSp", "Parch", "Fare"]

X = train_data[features]
y = train_data["Survived"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

numeric_features = ["Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Pclass", "Sex_binary"]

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

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])

clf.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

y_pred = clf.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print("Validation accuracy:", acc)

from sklearn.metrics import confusion_matrix

# cm = confusion_matrix(y_val, y_pred)
# print(cm)

# from sklearn.metrics import classification_report

# print(classification_report(y_val, y_pred))

