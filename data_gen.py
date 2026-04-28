import pandas as pd
import numpy as np
import os

def generate_dataset(filepath="data/loan.csv"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        return
        
    np.random.seed(42)
    n = 200
    
    genders = np.random.choice(['Male', 'Female'], n)
    ages = np.random.randint(20, 61, n)
    incomes = np.random.randint(30000, 100001, n)
    loan_amounts = np.random.randint(10000, 50001, n)
    credit_scores = np.random.randint(600, 801, n)
    employment_statuses = np.random.choice(['Employed', 'Unemployed'], n, p=[0.8, 0.2])
    
    # Base probability calculation based on features
    base_probs = (
        (incomes - 30000) / 70000 * 0.3 +
        (credit_scores - 600) / 200 * 0.4 +
        (ages - 20) / 40 * 0.1 +
        (employment_statuses == 'Employed') * 0.2
    )
    
    # Introduce bias: Males have higher approval rate
    probs = []
    for i in range(n):
        prob = base_probs[i]
        if genders[i] == 'Male':
            prob += 0.15 # 15% boost
        else:
            prob -= 0.05
        # Cap between 0.05 and 0.95
        prob = max(0.05, min(0.95, prob))
        probs.append(prob)
        
    loan_status = ['Approved' if np.random.rand() < p else 'Rejected' for p in probs]
    
    df = pd.DataFrame({
        'gender': genders,
        'age': ages,
        'income': incomes,
        'loan_amount': loan_amounts,
        'credit_score': credit_scores,
        'employment_status': employment_statuses,
        'loan_status': loan_status
    })
    
    df.to_csv(filepath, index=False)
