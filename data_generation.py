import pandas as pd
import numpy as np
import uuid
import os

def generate_crm_data(num_records=10000, random_seed=42):
    np.random.seed(random_seed)
    
    print(f"Generating {num_records} synthetic CRM records...")
    
    # Basic customer details
    customer_ids = [str(uuid.uuid4()) for _ in range(num_records)]
    ages = np.random.randint(18, 75, num_records)
    incomes = np.random.normal(70000, 25000, num_records)
    incomes = np.clip(incomes, 25000, 250000) # Clip to realistic values
    
    # Categorical features
    locations = np.random.choice(['Urban', 'Suburban', 'Rural'], num_records, p=[0.5, 0.3, 0.2])
    lead_sources = np.random.choice(['Organic Search', 'Paid Ads', 'Referrals', 'Social Media', 'Cold Call'], 
                                   num_records, p=[0.3, 0.25, 0.15, 0.2, 0.1])
    
    # Interaction history (base values)
    website_visits = np.random.poisson(5, num_records)
    email_opens = np.random.poisson(2, num_records)
    calls_made = np.random.poisson(1, num_records)
    
    # Calculate a raw "conversion score" to make the target variable dependent on features
    # Higher income, certain sources, and more interactions increase probability
    score = (incomes / 100000) * 0.5 + (website_visits * 0.2) + (email_opens * 0.3) + (calls_made * 0.4)
    
    # Adjust score based on lead source
    source_multipliers = {
        'Referrals': 2.0,
        'Organic Search': 1.2,
        'Paid Ads': 1.0,
        'Social Media': 0.8,
        'Cold Call': 0.5
    }
    for i in range(num_records):
        score[i] *= source_multipliers[lead_sources[i]]
        
    # Convert score to probability using sigmoid-like scaling
    prob = 1 / (1 + np.exp(-(score - np.median(score))))
    
    # Determine conversion
    converted = np.random.binomial(1, prob)
    
    # Deal size (only for converted, otherwise 0)
    # Deal size depends on income and lead source
    base_deal = np.random.normal(5000, 2000, num_records)
    deal_size = np.where(converted == 1, base_deal + (incomes * 0.05), 0)
    deal_size = np.clip(deal_size, 0, None) # Ensure non-negative
    
    # Create DataFrame
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Age': ages,
        'Income': incomes,
        'Location': locations,
        'LeadSource': lead_sources,
        'WebsiteVisits': website_visits,
        'EmailOpens': email_opens,
        'CallsMade': calls_made,
        'DealSize': deal_size,
        'Converted': converted
    })
    
    # Intentionally introduce some missing values for preprocessing practice
    print("Introducing missing values...")
    missing_mask_age = np.random.rand(num_records) < 0.05
    missing_mask_income = np.random.rand(num_records) < 0.08
    missing_mask_source = np.random.rand(num_records) < 0.03
    
    df.loc[missing_mask_age, 'Age'] = np.nan
    df.loc[missing_mask_income, 'Income'] = np.nan
    df.loc[missing_mask_source, 'LeadSource'] = np.nan
    
    # Intentionally introduce some outliers
    print("Introducing outliers...")
    outlier_idx_income = np.random.choice(df.index, 50, replace=False)
    df.loc[outlier_idx_income, 'Income'] = df.loc[outlier_idx_income, 'Income'] * np.random.uniform(5, 10, 50)
    
    outlier_idx_deals = np.random.choice(df[df['Converted'] == 1].index, 30, replace=False)
    df.loc[outlier_idx_deals, 'DealSize'] = df.loc[outlier_idx_deals, 'DealSize'] * np.random.uniform(4, 8, 30)

    # Save to CSV
    output_path = 'crm_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset generated and saved to '{output_path}'.")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())

if __name__ == "__main__":
    generate_crm_data()
