import pandas as pd

class LoanPredictionSystem:
    def __init__(self, eligibility_model, loan_amount_model, loan_type_model):
        self.eligibility_model = eligibility_model
        self.loan_amount_model = loan_amount_model
        self.loan_type_model = loan_type_model

    def predict(self, input_data: pd.DataFrame):
        # Loan eligibility
        eligibility = self.eligibility_model.predict(input_data)[0]
        eligibility_result = "Approved" if eligibility == 1 else "Rejected"

        # Predicted loan amount
        predicted_amount = self.loan_amount_model.predict(input_data)[0]

        # Compute EMI
        n = int(input_data["Tenure_Months"].values[0])
        r = float(input_data["Interest_Rate"].values[0]) / 100 / 12
        P = predicted_amount
        emi = (P * r * (1 + r) ** n) / ((1 + r) ** n - 1) if r > 0 else P / n

        # Recommended loan type
        loan_type = self.loan_type_model.predict(input_data)[0]

        return {
            "Loan Eligibility": eligibility_result,
            "Predicted Loan Amount": round(predicted_amount, 2),
            "Predicted EMI": round(emi, 2),
            "Recommended Loan Type": loan_type
        }
