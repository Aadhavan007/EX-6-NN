<H3>ENTER YOUR NAME: M AADHAVAN NAGARAJAN</H3>
<H3>ENTER YOUR REGISTER NO: 212225040001</H3>
<H3>EX. NO.6</H3>
<H3>DATE: 03/12/2026</H3>
<H1 ALIGN =CENTER>Heart attack prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>

```


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score


data = pd.read_csv("ChronicDisease.csv", low_memory=False)


X = data[['YearStart', 'YearEnd', 'LocationAbbr',
          'DataSource', 'DataValueType',
          'StratificationCategory1', 'Stratification1',
          'Question']]

y = data['Topic'].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


num = ['YearStart', 'YearEnd']
cat = ['LocationAbbr', 'DataSource', 'DataValueType',
       'StratificationCategory1', 'Stratification1', 'Question']

pre = ColumnTransformer([
    ('scale', StandardScaler(), num),
    ('encode', OneHotEncoder(handle_unknown='ignore'), cat)
])

X_train = pre.fit_transform(X_train)
X_test = pre.transform(X_test)


mlp = MLPClassifier(hidden_layer_sizes=(100, 50),
                    max_iter=30, random_state=42)
mlp.fit(X_train, y_train)

y_pred = mlp.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Accuracy:", acc * 100, "%")


print("\nClassification Report:")
print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


plt.plot(mlp.loss_curve_)
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("MLP Error Convergence")
plt.show()


```

<H3>Output:</H3>

<img width="1297" height="587" alt="image" src="https://github.com/user-attachments/assets/4dcab5f8-b54f-4363-9b90-414c2d047f6a" />
<img width="1287" height="766" alt="image" src="https://github.com/user-attachments/assets/521b4f6e-4d94-4bfe-9a3e-fa0ab67cf55d" />
<img width="1300" height="572" alt="image" src="https://github.com/user-attachments/assets/7d81e61e-06e2-46f1-9cbc-8acda8b8606e" />




<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
