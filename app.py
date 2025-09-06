from flask import Flask, request, render_template
import pandas as pd
import pickle





with open("loan_model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        # Get form values
        input_data = {
            "Age": int(request.form["Age"]),
            "Income": float(request.form["Income"]),
            "Credit_Score": float(request.form["Credit_Score"]),
            "Income_to_Expense_Ratio": float(request.form["Income_to_Expense_Ratio"]),
            "Marital_Status": request.form["Marital_Status"],
            "Guarantor": request.form["Guarantor"],
            "Dependents": int(request.form["Dependents"]),
            "Ongoing_Loans": int(request.form["Ongoing_Loans"]),
            "Ongoing_Loan_Amount": float(request.form["Ongoing_Loan_Amount"]),
            "Ongoing_Loan_EMI": float(request.form["Ongoing_Loan_EMI"]),
            "FD": request.form["FD"],
            "FD_Amount": float(request.form["FD_Amount"]),
            "Geo_Location": request.form["Geo_Location"],
            "Employment_Years": int(request.form["Employment_Years"]),
            "Tenure_Months": int(request.form["Tenure_Months"]),
            "Interest_Rate": float(request.form["Interest_Rate"])
        }

        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])

        # Get predictions
        result = model.predict(input_df)

        return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
