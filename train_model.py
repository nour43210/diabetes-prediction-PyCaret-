from pycaret.classification import *
import pandas as pd

# Load the dataset
data = pd.read_csv("diabetes (2).csv")

# Setup PyCaret
clf_setup = setup(
    data=data,
    target='Outcome',
    session_id=123
)

# Compare models and choose the best
best_model = compare_models()

# Save the model
save_model(best_model, "best_diabetes_model")
