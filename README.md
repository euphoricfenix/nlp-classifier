# NLP Support Ticket Classifier

This project implements an NLP classifier to categorize support tickets into Billing, Technical, or Other categories using a fine-tuned DistilBERT model and a FastAPI inference service.

## Setup

### Requirements
- Python 3.8+
- Install dependencies:
  \`\`\`bash
  pip install torch transformers fastapi uvicorn pandas scikit-learn requests
  \`\`\`

### Project Structure
- \`dataset.csv\`: Labeled dataset with 150 support ticket examples
- \`scripts/train.py\`: Script to train the DistilBERT model
- \`scripts/app.py\`: FastAPI service with \`/predict\` endpoint
- \`scripts/generate_dataset.py\`: Script to generate the training dataset
- \`scripts/generate_predictions.py\`: Script to create sample predictions
- \`predictions.json\`: Sample predictions output
- \`README.md\`: This documentation file

## Usage

### 1. Generate Dataset
Create the training dataset:
\`\`\`bash
python scripts/generate_dataset.py
\`\`\`

### 2. Train Model
Run the training script:
\`\`\`bash
python scripts/train.py
\`\`\`
- Outputs a trained model in \`./model\`
- Evaluates accuracy and F1-score on the test set

### 3. Run FastAPI Service
Start the FastAPI server:
\`\`\`bash
uvicorn scripts.app:app --host 0.0.0.0 --port 8000
\`\`\`
- The \`/predict\` endpoint accepts POST requests with JSON input

### 4. Test the API
Test the endpoint:
\`\`\`bash
curl -X POST -H "Content-Type: application/json" -d '{"text":"Payment failed"}' http://localhost:8000/predict
\`\`\`

Example output:
\`\`\`json
{"label": "Billing", "confidence": {"Billing": 0.95, "Technical": 0.02, "Other": 0.03}}
\`\`\`

### 5. Generate Sample Predictions
Create sample predictions:
\`\`\`bash
python scripts/generate_predictions.py
\`\`\`

## Model Details
- **Model**: DistilBERT (\`distilbert-base-uncased\`) fine-tuned for 3 epochs
- **Dataset**: 150 examples, split 80% train, 20% test
- **Categories**: Billing, Technical, Other
- **Metrics**: Evaluated using accuracy and weighted F1-score

## API Documentation
- **Endpoint**: \`POST /predict\`
- **Input**: JSON with \`text\` field
- **Output**: JSON with \`label\` and \`confidence\` scores

## Notes
- Ensure the dataset is balanced to avoid bias
- The model is saved in \`./model\` for inference
- Test the API with diverse inputs to verify robustness
\`\`\`

```python file="scripts/generate_dataset.py"
import pandas as pd
import random

# Set random seed for reproducibility
random.seed(42)

# Sample data for each category
billing_examples = [
    "Payment not processed for subscription",
    "Overcharged on my bill",
    "Cannot update payment method",
    "Refund request for cancelled service",
    "Billing cycle confusion",
    "Credit card declined",
    "Invoice not received",
    "Duplicate charges on account",
    "Subscription auto-renewal issue",
    "Payment failed during checkout",
    "Wrong amount charged",
    "Need receipt for payment",
    "Billing address update needed",
    "Proration charges unclear",
    "Tax calculation error",
    "Payment method expired",
    "Subscription downgrade billing",
    "Free trial not ending properly",
    "Coupon code not working",
    "International payment issues",
    "Bank transfer payment problems",
    "Subscription upgrade charges",
    "Billing statement missing",
    "Payment confirmation needed",
    "Account balance inquiry",
    "Automatic payment setup",
    "Billing frequency change",
    "Payment plan options",
    "Currency conversion charges",
    "Subscription pause billing",
    "Late payment fees",
    "Payment gateway error",
    "Billing contact information",
    "Invoice format request",
    "Payment history access",
    "Subscription renewal notice",
    "Payment method security",
    "Billing cycle adjustment",
    "Refund processing time",
    "Payment authorization failed",
    "Subscription cost breakdown",
    "Billing department contact",
    "Payment receipt duplicate",
    "Account credit application",
    "Billing notification settings",
    "Payment method verification",
    "Subscription billing date",
    "Refund policy question",
    "Payment processing delay",
    "Billing error correction"
]

technical_examples = [
    "App crashes on startup",
    "Cannot login to my account",
    "Server connection error",
    "Website loading slowly",
    "Feature not working properly",
    "Error message appearing",
    "Data synchronization issues",
    "Mobile app freezing",
    "API integration problems",
    "Database connection failed",
    "File upload not working",
    "Search function broken",
    "Email notifications not sending",
    "Password reset not working",
    "Two-factor authentication issues",
    "Browser compatibility problems",
    "Performance degradation",
    "System timeout errors",
    "Data export functionality broken",
    "Integration with third-party failed",
    "SSL certificate error",
    "Cache clearing needed",
    "Memory usage too high",
    "Backup restoration failed",
    "Security vulnerability concern",
    "API rate limiting issues",
    "Database query optimization",
    "Server maintenance notification",
    "Load balancing problems",
    "CDN configuration issues",
    "Monitoring alerts setup",
    "Log analysis request",
    "Performance metrics access",
    "System health check",
    "Error tracking setup",
    "Debugging assistance needed",
    "Code deployment issues",
    "Version control problems",
    "Testing environment setup",
    "Production deployment failed",
    "Configuration management",
    "Infrastructure scaling",
    "Network connectivity issues",
    "Firewall configuration",
    "DNS resolution problems",
    "Load testing results",
    "Security audit request",
    "Compliance check needed",
    "Data migration assistance",
    "System integration support"
]

other_examples = [
    "How to change my email address?",
    "How to cancel my plan?",
    "Account settings help",
    "General product information",
    "Feature request submission",
    "User guide access",
    "Training materials needed",
    "Account verification process",
    "Privacy policy questions",
    "Terms of service inquiry",
    "Contact information update",
    "Profile picture change",
    "Notification preferences",
    "Language settings change",
    "Time zone adjustment",
    "Account deletion request",
    "Data export request",
    "GDPR compliance inquiry",
    "Accessibility features",
    "Mobile app download",
    "Desktop application install",
    "Browser extension setup",
    "Keyboard shortcuts list",
    "Best practices guide",
    "Community forum access",
    "Webinar registration",
    "Product roadmap inquiry",
    "Partnership opportunities",
    "Reseller program information",
    "Educational discount",
    "Non-profit pricing",
    "Enterprise features demo",
    "Custom integration discussion",
    "Bulk user management",
    "Team collaboration setup",
    "Workspace organization",
    "Project management tips",
    "Workflow optimization",
    "Reporting capabilities",
    "Analytics dashboard setup",
    "Custom fields configuration",
    "Template creation help",
    "Import/export procedures",
    "Backup strategy advice",
    "Security best practices",
    "Compliance requirements",
    "Audit trail access",
    "User permissions setup",
    "Role-based access control",
    "Single sign-on setup",
    "Multi-tenant configuration"
]

# Create balanced dataset
data = []

# Add 50 examples from each category
for i in range(50):
    data.append({"text": billing_examples[i], "label": "Billing"})
    data.append({"text": technical_examples[i], "label": "Technical"})
    data.append({"text": other_examples[i], "label": "Other"})

# Create DataFrame and shuffle
df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
df.to_csv("dataset.csv", index=False)
print(f"Dataset created: dataset.csv with {len(df)} examples")
print(f"Label distribution:")
print(df['label'].value_counts())
