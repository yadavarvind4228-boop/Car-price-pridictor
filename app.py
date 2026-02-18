from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import os, pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
app.secret_key = "your_secret_key"

# ========== Auto-train model if missing ==========
if not os.path.exists("model.pkl"):
    data = pd.DataFrame({
        'year': [2015, 2016, 2017, 2018, 2019, 2020],
        'present_price': [5.5, 7.0, 9.0, 10.5, 12.0, 14.0],
        'kms_driven': [50000, 40000, 30000, 20000, 15000, 10000],
        'owner': [0, 0, 0, 1, 0, 0],
        'fuel_type_petrol': [1, 1, 0, 1, 0, 1],
        'selling_price': [3.5, 5.0, 6.5, 8.0, 9.0, 11.0]
    })
    model = LinearRegression()
    X = data[['year', 'present_price', 'kms_driven', 'owner', 'fuel_type_petrol']]
    y = data['selling_price']
    model.fit(X, y)
    pickle.dump(model, open('model.pkl', 'wb'))

model = pickle.load(open('model.pkl', 'rb'))

# ========== Fake User DB & History ==========
users = {}
user_history = {}

@app.route('/')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))

    username = session['username']
    history = user_history.get(username, [])
    last_pred = history[-1]['predicted_price'] if history else "—"
    return render_template('dashboard.html',
                           username=username,
                           history=history[-5:],  # show last 5
                           last_pred=last_pred,
                           total=len(history))

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))

    year = int(request.form['year'])
    present_price = float(request.form['present_price'])
    kms_driven = int(request.form['kms_driven'])
    owner = int(request.form['owner'])
    fuel_type = request.form['fuel_type']

    fuel_type_petrol = 1 if fuel_type == 'Petrol' else 0
    input_data = np.array([[year, present_price, kms_driven, owner, fuel_type_petrol]])
    prediction = model.predict(input_data)[0]
    output = round(prediction, 2)

    # Smart AI Tip
    if year < 2017:
        tip = "🚘 Older cars (>5 years) usually have lower resale value."
    elif fuel_type == 'Diesel':
        tip = "🛢️ Diesel cars have slightly lower resale in city markets."
    else:
        tip = "💡 Petrol cars in good condition retain better value."

    # Save prediction in user history
    username = session['username']
    if username not in user_history:
        user_history[username] = []
    user_history[username].append({
        'year': year,
        'price': present_price,
        'kms': kms_driven,
        'owner': owner,
        'fuel': fuel_type,
        'predicted_price': output
    })

    return render_template('result.html',
                           prediction_text=f"Estimated Car Price: ₹ {output} Lakh",
                           tip=tip)

# ========== Auth ==========
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = generate_password_hash(request.form['password'])
        if username in users:
            flash("Username already exists!", "error")
            return redirect(url_for('login'))
        users[username] = password
        user_history[username] = []
        flash("Account created successfully!", "success")
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and check_password_hash(users[username], password):
            session['username'] = username
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials!", "error")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash("Logged out successfully!", "success")
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
