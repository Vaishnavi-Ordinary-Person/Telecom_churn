import pickle
import gradio as gr

# Load model + scaler
with open("svm_churn_model.pkl", "rb") as f:
    svm_model, scaler = pickle.load(f)

# Prediction function
def predict_churn(tenure, monthly_charges):
    X = [[tenure, monthly_charges]]
    X_scaled = scaler.transform(X)
    pred = svm_model.predict(X_scaled)[0]
    prob = svm_model.predict_proba(X_scaled)[0][1]
    
    result = "📌 Churn" if pred == 1 else "✅ No Churn"
    return f"{result}\n💡 Churn Probability: {prob*100:.2f}%"

# Gradio UI
demo = gr.Interface(
    fn=predict_churn,
    inputs=[
        gr.Slider(minimum=0, maximum=72, step=1, label="🗓 Tenure (months)"),
        gr.Slider(minimum=0, maximum=200, step=1, label="💰 Monthly Charges ($)")
    ],
    outputs=gr.Textbox(label="📊 Prediction"),
    title="📞 Telecom Churn Prediction (SVM)",
    description=(
        "Predict whether a telecom customer will churn based on tenure and monthly charges. "
        "Adjust the sliders and see the prediction instantly! 🎯"
    ),
    theme="default"
)

demo.launch(share=True)


