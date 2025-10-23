from flask import Flask,request,app,render_template
from flask import Response
import pickle
import numpy as np
import pandas as pd


app = Flask(__name__)

scaler = pickle.load(open(r"Model\standardscale.pkl",'rb'))
model = pickle.load(open(r"Model\modelforpridicatin.pkl",'rb'))


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST', 'GET'])
def predict():
    result = ""
    if request.method == "POST":

        Pregnancies = int(request.form.get("Pregnancies"))
        Glucose  = float(request.form.get("Glucose"))
        BloodPressure = float(request.form.get("BloodPressure"))
        SkinThickness = float(request.form.get("SkinThickness"))
        Insulin = float(request.form.get("Insulin"))
        BMI = float(request.form.get("BMI"))
        DiabetesPedigreeFunction = float(request.form.get("DiabetesPedigreeFunction"))
        Age = float(request.form.get("Age"))

        new_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                              Insulin, BMI, DiabetesPedigreeFunction, Age]])
        
        scaled_data = scaler.transform(new_data)

        prediction = model.predict(scaled_data)[0]

        if prediction == 1:
            result = "The person is likely diabetic."
        else:
            result = "The person is likely not diabetic."
        
        return render_template("standard.html", result = result)

    else:
      return  render_template('home.html')





if __name__ == '__main__':
    app.run(debug=True)
