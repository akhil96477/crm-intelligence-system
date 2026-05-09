import requests
import json

# Define the API endpoint
url = "http://localhost:5000/predict"

# Create some test data (unseen/edge cases)
test_data = [
    {
        # High value lead
        "CustomerID": "test-lead-1",
        "Age": 45,
        "Income": 150000,
        "Location": "Urban",
        "LeadSource": "Referrals",
        "WebsiteVisits": 25,
        "EmailOpens": 10,
        "CallsMade": 5,
        "DealSize": 0
    },
    {
        # Low value lead
        "CustomerID": "test-lead-2",
        "Age": 22,
        "Income": 35000,
        "Location": "Rural",
        "LeadSource": "Cold Call",
        "WebsiteVisits": 1,
        "EmailOpens": 0,
        "CallsMade": 0,
        "DealSize": 0
    },
    {
        # Edge case: Missing some data (API might fail if not handled, but preprocessor handles missing!)
        "CustomerID": "test-lead-3",
        "Age": None,
        "Income": None,
        "Location": "Suburban",
        "LeadSource": "Organic Search",
        "WebsiteVisits": 5,
        "EmailOpens": 1,
        "CallsMade": 1,
        "DealSize": 0
    }
]

headers = {'Content-type': 'application/json'}

print("Testing CRM API with unseen data...")
try:
    response = requests.post(url, data=json.dumps(test_data), headers=headers)
    
    if response.status_code == 200:
        print("\nSuccess! Predictions received:\n")
        predictions = response.json()['predictions']
        for p in predictions:
            print(f"Customer: {p['CustomerID']}")
            print(f"  Probability of Conversion: {p['Conversion_Probability']:.2f}")
            print(f"  Will Convert: {'Yes' if p['Will_Convert'] == 1 else 'No'}\n")
    else:
        print(f"API Request Failed with status code: {response.status_code}")
        print(response.text)
except requests.exceptions.ConnectionError:
    print("Error: Could not connect to the API. Is it running? (Run 'python api.py' first)")
