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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report


data=pd.read_csv("heart.csv")

print("First 5 Rows:")
print(data.head())

print("\nMissing Values:")
print(data.isnull().values.any())


data = data.drop_duplicates()

X = data.drop('target', axis=1)
y = data['target']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = MLPClassifier(
    hidden_layer_sizes=(500, 500),
    max_iter=1500,
    random_state=48,
    alpha=0.001
)


model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)


accuracy = accuracy_score(y_test, y_pred)
cmatrix = confusion_matrix(y_test, y_pred)
crep = classification_report(y_test, y_pred)

print("Accuracy:")
print(accuracy)
print("\nConfusion Matrix:")
print(cmatrix)

print("\nClassification Report:")
print(crep)


plt.plot(model.loss_curve_)
plt.title("Model Loss Convergence")
plt.xlabel("No of Iteration")
plt.ylabel("Training Loss")
plt.show()
```

<H3>Output:</H3>

<img width="1283" height="726" alt="image" src="https://github.com/user-attachments/assets/d6bb5148-29eb-46d6-8498-485b7debe18d" />
<img width="1277" height="560" alt="image" src="https://github.com/user-attachments/assets/882b011c-61bd-45f3-be13-447fec0fffc5" />


<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
