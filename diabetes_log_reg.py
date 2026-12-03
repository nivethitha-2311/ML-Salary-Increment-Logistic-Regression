import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

df = pd.read_csv("diabetes.csv")

print("\nDiabetes Dataset")
print(df)

X = df[["Glucose","BMI","Age"]]
y = df["Outcome"]


model = LogisticRegression()

model.fit(X, y)

sample = np.array([[150, 33.6, 50]])

prediction = model.predict(sample)

probability = model.predict_proba(sample)

print("\nPrediction =", prediction[0])

print("No Diabetes Probability =",probability[0][0])

print("Diabetes Probability =",probability[0][1])

if prediction[0] == 1:

    print("Result = DIABETES")

else:

    print("Result = NO DIABETES")