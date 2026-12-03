import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

# READ CSV FILE

df = pd.read_csv("employee_salary_increment.csv")

print("\nEmployee Dataset")
print(df)

# FEATURES AND TARGET

# Features:
# WorkingHours
# Rating

X = df[[
    "WorkingHours",
    "Rating"
]]


# Target:
# 0 = No Increment
# 1 = Increment

y = df["SalaryIncrement"]

# CREATE LOGISTIC REGRESSION MODEL

model = LogisticRegression()

# TRAIN MODEL

model.fit(X, y)

# SAMPLE EMPLOYEE INPUT


# Working Hours = 9
# Rating = 4.5

sample = np.array([
    [9, 4.5]
])


# PREDICT SALARY INCREMENT

prediction = model.predict(sample)

# PREDICT PROBABILITY

probability = model.predict_proba(sample)

# DISPLAY RESULT

print("\nPrediction =", prediction[0])

print(
    "No Increment Probability =",
    probability[0][0]
)

print(
    "Increment Probability =",
    probability[0][1]
)

# FINAL RESULT

if prediction[0] == 1:

    print("Result = SALARY INCREMENT")

else:

    print("Result = NO SALARY INCREMENT")