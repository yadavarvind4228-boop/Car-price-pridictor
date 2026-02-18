# train_model.py
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Expanded sample dataset
data = {
    'year': [
        2010, 2011, 2012, 2013, 2014,
        2015, 2016, 2017, 2018, 2019,
        2020, 2021, 2022, 2023, 2024,
        2016, 2017, 2018, 2019, 2020
    ],
    'present_price': [
        3.5, 4.0, 4.8, 5.0, 5.2,
        5.5, 7.0, 9.0, 10.5, 12.0,
        14.0, 15.5, 18.0, 20.0, 22.0,
        6.5, 8.0, 9.5, 11.0, 13.0
    ],
    'kms_driven': [
        70000, 65000, 60000, 55000, 52000,
        50000, 40000, 30000, 20000, 15000,
        10000, 8000, 5000, 3000, 1000,
        35000, 25000, 15000, 12000, 9000
    ],
    'owner': [
        0, 0, 1, 0, 0,
        0, 0, 0, 1, 0,
        0, 0, 0, 0, 0,
        1, 0, 0, 1, 0
    ],
    'fuel_type_petrol': [
        1, 1, 0, 1, 0,
        1, 1, 0, 1, 0,
        1, 1, 1, 1, 1,
        0, 0, 1, 1, 0
    ],
    'selling_price': [
        2.0, 2.5, 3.0, 3.2, 3.4,
        3.5, 5.0, 6.5, 8.0, 9.0,
        11.0, 12.5, 14.0, 16.0, 18.0,
        4.5, 6.0, 7.5, 9.0, 10.5
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Define features and target
X = df[['year', 'present_price', 'kms_driven', 'owner', 'fuel_type_petrol']]
y = df['selling_price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))
print("✅ Model trained successfully and saved as model.pkl")
