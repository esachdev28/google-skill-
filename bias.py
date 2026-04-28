import pandas as pd

def calculate_bias_metrics(df, model=None):
    if model is None:
        # Calculate from dataset
        males = df[df['gender'] == 'Male']
        females = df[df['gender'] == 'Female']
        
        male_approval = (males['loan_status'] == 'Approved').mean()
        female_approval = (females['loan_status'] == 'Approved').mean()
    else:
        # Calculate from model predictions
        df_copy = df.copy()
        preds = []
        for i in range(len(df_copy)):
            row_dict = df_copy.iloc[i].to_dict()
            if 'loan_status' in row_dict:
                del row_dict['loan_status']
            p = model.predict(row_dict)
            preds.append(1 if p['prediction'] == 'Approved' else 0)
        
        df_copy['pred_status'] = preds
        
        males = df_copy[df_copy['gender'] == 'Male']
        females = df_copy[df_copy['gender'] == 'Female']
        
        male_approval = males['pred_status'].mean()
        female_approval = females['pred_status'].mean()

    demographic_parity = male_approval - female_approval
    disparate_impact = female_approval / male_approval if male_approval > 0 else 0
    
    explanation = f"Males are approved at a rate of {male_approval:.1%}, while females are approved at {female_approval:.1%}. "
    if demographic_parity > 0.05:
         explanation += f"This shows a bias difference of {demographic_parity:.1%}, indicating a potential unfair advantage for males."
    elif demographic_parity < -0.05:
         explanation += f"This shows a bias difference of {-demographic_parity:.1%}, indicating a potential unfair advantage for females."
    else:
         explanation += "The rates are relatively balanced."
         
    return {
        'male_approval_rate': float(male_approval),
        'female_approval_rate': float(female_approval),
        'bias_difference': float(demographic_parity),
        'disparate_impact': float(disparate_impact),
        'explanation': explanation,
        'is_biased': abs(demographic_parity) > 0.05
    }

def fix_bias_rebalance(df):
    males = df[df['gender'] == 'Male']
    females = df[df['gender'] == 'Female']
    
    min_len = min(len(males), len(females))
    
    males_sampled = males.sample(n=min_len, random_state=42)
    females_sampled = females.sample(n=min_len, random_state=42)
    
    return pd.concat([males_sampled, females_sampled]).sample(frac=1, random_state=42).reset_index(drop=True)
