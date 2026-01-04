"""
Advanced Medical NLP Pipeline with BioBERT and Fine-tuning Capabilities
Includes medical-specific models and training procedures
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Tuple
import json

class MedicalSentimentDataset(Dataset):
    """
    Custom dataset for medical sentiment analysis fine-tuning
    """
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class AdvancedMedicalNLP:
    """
    Advanced medical NLP system using BioBERT and domain-specific models
    """
    
    def __init__(self, use_biobert: bool = True):
        """
        Initialize advanced medical NLP pipeline
        
        Args:
            use_biobert: Whether to use BioBERT (better for medical text) or standard BERT
        """
        self.use_biobert = use_biobert
        
        # Model names
        if use_biobert:
            self.ner_model_name = "dmis-lab/biobert-base-cased-v1.1"
            self.sentiment_model_name = "bvanaken/ClinicalBERT"
        else:
            self.ner_model_name = "bert-base-cased"
            self.sentiment_model_name = "distilbert-base-uncased"
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
    def load_ner_model(self):
        """Load pre-trained NER model for medical entity extraction"""
        tokenizer = AutoTokenizer.from_pretrained(self.ner_model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            self.ner_model_name,
            num_labels=9  # B-SYMPTOM, I-SYMPTOM, B-TREATMENT, I-TREATMENT, etc.
        )
        model.to(self.device)
        return tokenizer, model
    
    def load_sentiment_model(self):
        """Load pre-trained sentiment classification model"""
        tokenizer = AutoTokenizer.from_pretrained(self.sentiment_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.sentiment_model_name,
            num_labels=3  # Anxious, Neutral, Reassured
        )
        model.to(self.device)
        return tokenizer, model
    
    def fine_tune_sentiment_model(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: List[str] = None,
        val_labels: List[int] = None,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5
    ):
        """
        Fine-tune BERT model for medical sentiment classification
        
        Args:
            train_texts: Training text samples
            train_labels: Training labels (0: Anxious, 1: Neutral, 2: Reassured)
            val_texts: Validation text samples
            val_labels: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            
        Returns:
            Fine-tuned model and tokenizer
        """
        print("Loading tokenizer and model...")
        tokenizer, model = self.load_sentiment_model()
        
        # Create datasets
        print("Creating datasets...")
        train_dataset = MedicalSentimentDataset(train_texts, train_labels, tokenizer)
        
        val_dataset = None
        if val_texts and val_labels:
            val_dataset = MedicalSentimentDataset(val_texts, val_labels, tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            evaluation_strategy="epoch" if val_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if val_dataset else False,
            metric_for_best_model="accuracy" if val_dataset else None,
        )
        
        # Define compute metrics function
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            accuracy = (predictions == labels).mean()
            return {"accuracy": accuracy}
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics if val_dataset else None,
        )
        
        # Train
        print("Starting training...")
        trainer.train()
        
        print("Training complete!")
        return model, tokenizer
    
    def prepare_training_data(self) -> Tuple[List[str], List[int]]:
        """
        Prepare synthetic training data for medical sentiment classification
        
        Returns:
            Tuple of (texts, labels)
        """
        # Synthetic training data for demonstration
        # In practice, you would use a proper medical sentiment dataset
        
        # Label mapping: 0 = Anxious, 1 = Neutral, 2 = Reassured
        training_data = [
            # Anxious examples (0)
            ("I'm really worried about the pain in my chest", 0),
            ("The symptoms are concerning me a lot", 0),
            ("I'm afraid this might be serious", 0),
            ("I can't stop thinking about what might be wrong", 0),
            ("This pain is making me very anxious", 0),
            ("I'm scared about what the tests might show", 0),
            ("What if it's something serious?", 0),
            ("I'm nervous about the diagnosis", 0),
            
            # Neutral examples (1)
            ("I've been experiencing some discomfort", 1),
            ("The pain started last week", 1),
            ("I take medication twice daily", 1),
            ("My symptoms include headache and fatigue", 1),
            ("I have a follow-up appointment next month", 1),
            ("The doctor recommended physical therapy", 1),
            ("I've completed the treatment plan", 1),
            ("My last checkup was in January", 1),
            
            # Reassured examples (2)
            ("That's a relief to hear!", 2),
            ("I'm feeling much better now", 2),
            ("Thank you, doctor, that's great news", 2),
            ("I'm glad everything looks good", 2),
            ("That makes me feel a lot better", 2),
            ("I'm happy with the progress", 2),
            ("The treatment is working well", 2),
            ("I appreciate the good news", 2),
        ]
        
        texts = [item[0] for item in training_data]
        labels = [item[1] for item in training_data]
        
        return texts, labels
    
    def extract_medical_entities_advanced(
        self,
        text: str,
        tokenizer,
        model
    ) -> Dict[str, List[str]]:
        """
        Advanced medical entity extraction using fine-tuned BioBERT
        
        Args:
            text: Input medical text
            tokenizer: Pre-trained tokenizer
            model: Fine-tuned NER model
            
        Returns:
            Dictionary of extracted entities
        """
        # Tokenize input
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)
        
        # Define label mapping (example)
        id2label = {
            0: 'O',
            1: 'B-SYMPTOM',
            2: 'I-SYMPTOM',
            3: 'B-TREATMENT',
            4: 'I-TREATMENT',
            5: 'B-DIAGNOSIS',
            6: 'I-DIAGNOSIS',
            7: 'B-BODY_PART',
            8: 'I-BODY_PART'
        }
        
        # Convert predictions to labels
        tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        pred_labels = [id2label.get(p.item(), 'O') for p in predictions[0]]
        
        # Extract entities
        entities = {
            'symptoms': [],
            'treatments': [],
            'diagnoses': [],
            'body_parts': []
        }
        
        current_entity = []
        current_type = None
        
        for token, label in zip(tokens, pred_labels):
            if label.startswith('B-'):
                if current_entity:
                    # Save previous entity
                    entity_text = tokenizer.convert_tokens_to_string(current_entity)
                    if current_type == 'SYMPTOM':
                        entities['symptoms'].append(entity_text)
                    elif current_type == 'TREATMENT':
                        entities['treatments'].append(entity_text)
                    elif current_type == 'DIAGNOSIS':
                        entities['diagnoses'].append(entity_text)
                    elif current_type == 'BODY_PART':
                        entities['body_parts'].append(entity_text)
                
                # Start new entity
                current_entity = [token]
                current_type = label.split('-')[1]
            
            elif label.startswith('I-') and current_entity:
                current_entity.append(token)
            
            else:
                if current_entity:
                    # Save entity
                    entity_text = tokenizer.convert_tokens_to_string(current_entity)
                    if current_type == 'SYMPTOM':
                        entities['symptoms'].append(entity_text)
                    elif current_type == 'TREATMENT':
                        entities['treatments'].append(entity_text)
                    elif current_type == 'DIAGNOSIS':
                        entities['diagnoses'].append(entity_text)
                    elif current_type == 'BODY_PART':
                        entities['body_parts'].append(entity_text)
                
                current_entity = []
                current_type = None
        
        return entities
    
    def predict_sentiment(
        self,
        text: str,
        tokenizer,
        model
    ) -> Dict[str, any]:
        """
        Predict sentiment using fine-tuned model
        
        Args:
            text: Input text
            tokenizer: Pre-trained tokenizer
            model: Fine-tuned sentiment model
            
        Returns:
            Dictionary with sentiment prediction and confidence
        """
        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get prediction
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        # Map prediction to label
        label_map = {0: "Anxious", 1: "Neutral", 2: "Reassured"}
        
        return {
            "sentiment": label_map[prediction],
            "confidence": round(confidence, 4),
            "probabilities": {
                "Anxious": round(probabilities[0][0].item(), 4),
                "Neutral": round(probabilities[0][1].item(), 4),
                "Reassured": round(probabilities[0][2].item(), 4)
            }
        }


def demonstrate_advanced_pipeline():
    """
    Demonstrate the advanced medical NLP pipeline
    """
    print("=" * 80)
    print("ADVANCED MEDICAL NLP PIPELINE DEMONSTRATION")
    print("=" * 80)
    
    # Initialize pipeline
    pipeline = AdvancedMedicalNLP(use_biobert=False)  # Set to True for BioBERT
    
    # Prepare training data
    print("\n1. PREPARING TRAINING DATA")
    print("-" * 80)
    train_texts, train_labels = pipeline.prepare_training_data()
    print(f"Training samples: {len(train_texts)}")
    print(f"Label distribution: Anxious={train_labels.count(0)}, "
          f"Neutral={train_labels.count(1)}, Reassured={train_labels.count(2)}")
    
    # Fine-tune sentiment model (commented out to save time)
    # Uncomment to actually train
    """
    print("\n2. FINE-TUNING SENTIMENT MODEL")
    print("-" * 80)
    model, tokenizer = pipeline.fine_tune_sentiment_model(
        train_texts,
        train_labels,
        epochs=3,
        batch_size=4
    )
    
    # Save model
    model.save_pretrained("./medical_sentiment_model")
    tokenizer.save_pretrained("./medical_sentiment_model")
    print("Model saved to ./medical_sentiment_model")
    """
    
    # Load model for prediction
    print("\n3. LOADING MODEL FOR PREDICTION")
    print("-" * 80)
    tokenizer, model = pipeline.load_sentiment_model()
    
    # Test sentiment prediction
    print("\n4. TESTING SENTIMENT PREDICTION")
    print("-" * 80)
    test_texts = [
        "I'm really worried about this pain",
        "The treatment is going well",
        "That's great news, thank you doctor"
    ]
    
    for text in test_texts:
        result = pipeline.predict_sentiment(text, tokenizer, model)
        print(f"\nText: \"{text}\"")
        print(f"Prediction: {json.dumps(result, indent=2)}")
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    demonstrate_advanced_pipeline()
