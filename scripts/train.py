import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    DistilBertTokenizer, 
    DistilBertForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from torch.utils.data import Dataset
import os

# Custom Dataset class
class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label_map = {"Billing": 0, "Technical": 1, "Other": 2}
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.label_map[self.labels[idx]]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=-1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    
    return {
        "accuracy": accuracy,
        "f1": f1,
    }

def main():
    # Check if dataset exists
    if not os.path.exists("dataset.csv"):
        print("Dataset not found. Please run generate_dataset.py first.")
        return
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv("dataset.csv")
    texts = df["text"].values
    labels = df["label"].values
    
    print(f"Dataset loaded with {len(df)} examples")
    print(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Split dataset
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Train set: {len(train_texts)} examples")
    print(f"Test set: {len(test_texts)} examples")
    
    # Initialize tokenizer and model
    print("Loading tokenizer and model...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=3
    )
    
    # Create datasets
    train_dataset = TicketDataset(train_texts, train_labels, tokenizer)
    test_dataset = TicketDataset(test_texts, test_labels, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./model",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir="./logs",
        logging_steps=10,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to=None,  # Disable wandb logging
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train model
    print("Starting training...")
    trainer.train()
    
    # Evaluate model
    print("Evaluating model...")
    eval_results = trainer.evaluate()
    print(f"Evaluation results: {eval_results}")
    
    # Generate detailed classification report
    predictions = trainer.predict(test_dataset)
    y_pred = predictions.predictions.argmax(-1)
    y_true = predictions.label_ids
    
    label_names = ["Billing", "Technical", "Other"]
    report = classification_report(y_true, y_pred, target_names=label_names)
    print("\nDetailed Classification Report:")
    print(report)
    
    # Save model and tokenizer
    print("Saving model and tokenizer...")
    model.save_pretrained("./model")
    tokenizer.save_pretrained("./model")
    
    print("Model training complete!")
    print("Model and tokenizer saved to ./model directory")

if __name__ == "__main__":
    main()
