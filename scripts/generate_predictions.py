import requests
import json
import time
import sys

# Sample test tickets
test_tickets = [
    "Payment failed during checkout",
    "App crashes when opening settings", 
    "How to update my subscription plan?",
    "Server connection error",
    "Incorrect billing amount",
    "Cannot login to my account",
    "How to change my email address?",
    "Database synchronization issues",
    "Refund request for cancelled service",
    "Feature not working properly",
    "Account settings help",
    "Website loading slowly",
    "Subscription auto-renewal issue",
    "Error message appearing constantly",
    "General product information needed"
]

def check_api_health(base_url):
    """Check if the API is running and healthy"""
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            return health_data.get("model_loaded", False)
        return False
    except requests.exceptions.RequestException:
        return False

def generate_predictions(base_url="http://localhost:8000"):
    """Generate predictions for test tickets"""
    
    # Check if API is running
    print("Checking API health...")
    if not check_api_health(base_url):
        print("❌ API is not running or model is not loaded.")
        print("Please start the FastAPI server first:")
        print("uvicorn scripts.app:app --host 0.0.0.0 --port 8000")
        return False
    
    print("✅ API is healthy and model is loaded.")
    
    predictions = []
    
    print(f"\nGenerating predictions for {len(test_tickets)} test tickets...")
    
    for i, ticket in enumerate(test_tickets, 1):
        try:
            print(f"Processing ticket {i}/{len(test_tickets)}: {ticket[:50]}...")
            
            response = requests.post(
                f"{base_url}/predict",
                json={"text": ticket},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                predictions.append({
                    "text": ticket,
                    "predicted_label": result["label"],
                    "confidence": result["confidence"]
                })
                print(f"  → Predicted: {result['label']} (confidence: {result['confidence'][result['label']]})")
            else:
                print(f"  ❌ Error: {response.status_code} - {response.text}")
                
        except requests.exceptions.RequestException as e:
            print(f"  ❌ Request failed: {str(e)}")
            continue
        
        # Small delay to avoid overwhelming the API
        time.sleep(0.1)
    
    if predictions:
        # Save predictions to JSON file
        with open("predictions.json", "w") as f:
            json.dump(predictions, f, indent=2)
        
        print(f"\n✅ Successfully generated {len(predictions)} predictions!")
        print("📁 Predictions saved to predictions.json")
        
        # Print summary
        label_counts = {}
        for pred in predictions:
            label = pred["predicted_label"]
            label_counts[label] = label_counts.get(label, 0) + 1
        
        print("\n📊 Prediction Summary:")
        for label, count in label_counts.items():
            print(f"  {label}: {count} tickets")
        
        return True
    else:
        print("❌ No predictions were generated successfully.")
        return False

if __name__ == "__main__":
    success = generate_predictions()
    sys.exit(0 if success else 1)
