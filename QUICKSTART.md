# 🚀 Quick Start Guide - Medical NLP Pipeline

## Table of Contents
1. [Installation](#installation)
2. [Running the Basic Pipeline](#basic)
3. [Running the Advanced Pipeline](#advanced)
4. [Using the Jupyter Notebook](#jupyter)
5. [Troubleshooting](#troubleshooting)

---

## 1. Installation <a id="installation"></a>

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-enabled GPU for faster processing

### Step-by-Step Installation

```bash
# Create a new directory for the project
mkdir medical-nlp-pipeline
cd medical-nlp-pipeline

# Copy all project files to this directory
# (medical_nlp_pipeline.py, advanced_medical_nlp.py, requirements.txt, etc.)

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Verify installation
python -c "import spacy; import transformers; print('✅ Installation successful!')"
```

---

## 2. Running the Basic Pipeline <a id="basic"></a>

The basic pipeline demonstrates all core functionality:
- Medical entity extraction
- Structured summarization
- Keyword extraction
- Sentiment analysis
- SOAP note generation

### Option 1: Run with Default Transcript

```bash
python medical_nlp_pipeline.py
```

This will process the sample transcript included in the script and display all results.

### Option 2: Run with Custom Transcript

```python
from medical_nlp_pipeline import MedicalNLPPipeline
import json

# Initialize pipeline
pipeline = MedicalNLPPipeline()

# Your custom transcript
transcript = """
Doctor: How are you feeling today?
Patient: I've been having severe headaches for the past week.
Doctor: Can you describe the pain?
Patient: It's a throbbing pain on the right side of my head.
"""

# Extract entities
entities = pipeline.extract_medical_entities(transcript)
print("Entities:", json.dumps(entities, indent=2))

# Generate summary
summary = pipeline.generate_medical_summary(transcript)
print("Summary:", json.dumps(summary, indent=2))

# Analyze sentiment
sentiment = pipeline.analyze_sentiment("I'm worried about these headaches")
print("Sentiment:", json.dumps(sentiment, indent=2))

# Generate SOAP note
soap = pipeline.generate_soap_note(transcript)
print("SOAP Note:", json.dumps(soap, indent=2))
```

### Expected Output

```
================================================================================
MEDICAL NLP PIPELINE - ANALYSIS RESULTS
================================================================================

1. MEDICAL ENTITY EXTRACTION
--------------------------------------------------------------------------------
{
  "symptoms": ["Neck Pain", "Back Pain", "Head Impact"],
  "diagnosis": ["Whiplash Injury"],
  "treatment": ["10 Physiotherapy Sessions", "Painkillers"],
  "temporal_info": ["September 1st", "12:30", "four weeks"]
}

2. STRUCTURED MEDICAL SUMMARY
--------------------------------------------------------------------------------
{
  "Patient_Name": "Ms. Jones",
  "Symptoms": ["Neck pain", "Back pain", "Head impact"],
  "Diagnosis": "Whiplash injury",
  "Treatment": ["10 physiotherapy sessions", "Painkillers"],
  "Current_Status": "Occasional backache",
  "Prognosis": "Full recovery expected within six months"
}

... (continues with other sections)
```

---

## 3. Running the Advanced Pipeline <a id="advanced"></a>

The advanced pipeline demonstrates:
- BioBERT integration
- Fine-tuning capabilities
- Medical-specific models

### Basic Usage

```bash
python advanced_medical_nlp.py
```

### Fine-Tuning for Medical Sentiment

```python
from advanced_medical_nlp import AdvancedMedicalNLP

# Initialize pipeline
pipeline = AdvancedMedicalNLP(use_biobert=True)

# Prepare training data
train_texts, train_labels = pipeline.prepare_training_data()

# Fine-tune (this takes time - comment out for quick testing)
model, tokenizer = pipeline.fine_tune_sentiment_model(
    train_texts,
    train_labels,
    epochs=3,
    batch_size=4
)

# Save model
model.save_pretrained("./my_medical_sentiment_model")
tokenizer.save_pretrained("./my_medical_sentiment_model")
```

### Using Pre-trained Medical Models

```python
from advanced_medical_nlp import AdvancedMedicalNLP

# Load with ClinicalBERT
pipeline = AdvancedMedicalNLP(use_biobert=False)
tokenizer, model = pipeline.load_sentiment_model()

# Predict sentiment
result = pipeline.predict_sentiment(
    "I'm feeling much better after the treatment",
    tokenizer,
    model
)
print(result)
```

---

## 4. Using the Jupyter Notebook <a id="jupyter"></a>

### Launch Jupyter

```bash
# Make sure you're in the virtual environment
jupyter notebook
```

### Open the Demo Notebook

1. Navigate to `medical_nlp_demo.ipynb`
2. Run cells sequentially
3. Experiment with custom inputs

### Interactive Features

The notebook provides:
- ✅ Step-by-step execution
- ✅ Visualization of results
- ✅ Performance metrics
- ✅ Custom input testing
- ✅ Export functionality

### Modify for Your Data

```python
# In the notebook, find the "Test with Custom Input" section
custom_transcript = """
Your custom medical transcript here...
"""

# Run the analysis
custom_summary = pipeline.generate_medical_summary(custom_transcript)
print(json.dumps(custom_summary, indent=2))
```

---

## 5. Troubleshooting <a id="troubleshooting"></a>

### Common Issues and Solutions

#### Issue 1: spaCy Model Not Found

```
Error: Can't find model 'en_core_web_sm'
```

**Solution:**
```bash
python -m spacy download en_core_web_sm
```

#### Issue 2: Torch/CUDA Issues

```
Error: CUDA out of memory
```

**Solution:**
```python
# Reduce batch size in training arguments
per_device_train_batch_size=4  # Try 2 or 1
```

Or disable CUDA:
```python
import torch
device = torch.device("cpu")  # Force CPU usage
```

#### Issue 3: Transformers Model Download Issues

```
Error: Connection timeout when downloading model
```

**Solution:**
```bash
# Pre-download models
python -c "from transformers import AutoModel; AutoModel.from_pretrained('distilbert-base-uncased')"
```

#### Issue 4: Memory Issues

```
Error: MemoryError
```

**Solution:**
```python
# Process shorter segments
def process_long_transcript(transcript, max_length=1000):
    segments = [transcript[i:i+max_length] 
                for i in range(0, len(transcript), max_length)]
    
    results = []
    for segment in segments:
        result = pipeline.process(segment)
        results.append(result)
    
    return merge_results(results)
```

#### Issue 5: Slow Processing

**Solution:**
```python
# Use smaller models
model_name = "distilbert-base-uncased"  # Instead of bert-large

# Reduce max_length
tokenizer(text, max_length=128)  # Instead of 512

# Use GPU if available
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
```

---

## Performance Optimization Tips

### 1. Use Smaller Models for Testing
```python
# Fast testing
pipeline = MedicalNLPPipeline()  # Uses spaCy + DistilBERT

# Production
pipeline = AdvancedMedicalNLP(use_biobert=True)  # Uses BioBERT
```

### 2. Batch Processing
```python
def process_multiple_transcripts(transcripts):
    results = []
    for transcript in transcripts:
        result = pipeline.process(transcript)
        results.append(result)
    return results
```

### 3. Cache Results
```python
import json
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_analysis(transcript):
    return pipeline.generate_medical_summary(transcript)
```

---

## Testing the Installation

### Quick Test Script

Create `test_installation.py`:

```python
#!/usr/bin/env python3
"""Quick test script to verify installation"""

import sys

def test_imports():
    """Test if all required packages are installed"""
    print("Testing imports...")
    try:
        import spacy
        import transformers
        import torch
        import numpy
        import pandas
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_spacy_model():
    """Test if spaCy model is downloaded"""
    print("\nTesting spaCy model...")
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("This is a test.")
        print("✅ spaCy model loaded successfully")
        return True
    except Exception as e:
        print(f"❌ spaCy model error: {e}")
        return False

def test_transformers():
    """Test if transformers work"""
    print("\nTesting transformers...")
    try:
        from transformers import pipeline
        classifier = pipeline('sentiment-analysis')
        result = classifier("This is great!")
        print(f"✅ Transformers working: {result}")
        return True
    except Exception as e:
        print(f"❌ Transformers error: {e}")
        return False

def test_medical_pipeline():
    """Test if our medical pipeline works"""
    print("\nTesting medical pipeline...")
    try:
        from medical_nlp_pipeline import MedicalNLPPipeline
        pipeline = MedicalNLPPipeline()
        
        test_text = "Patient has neck pain and back pain."
        entities = pipeline.extract_medical_entities(test_text)
        
        print(f"✅ Medical pipeline working")
        print(f"   Extracted entities: {entities}")
        return True
    except Exception as e:
        print(f"❌ Medical pipeline error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("MEDICAL NLP PIPELINE - INSTALLATION TEST")
    print("=" * 60)
    
    tests = [
        test_imports(),
        test_spacy_model(),
        test_transformers(),
        test_medical_pipeline()
    ]
    
    print("\n" + "=" * 60)
    if all(tests):
        print("✅ ALL TESTS PASSED - Installation successful!")
        print("=" * 60)
        sys.exit(0)
    else:
        print("❌ SOME TESTS FAILED - Please check errors above")
        print("=" * 60)
        sys.exit(1)
```

Run the test:
```bash
python test_installation.py
```

---

## Next Steps

1. ✅ **Complete Installation**: Follow steps above
2. ✅ **Run Test Script**: Verify everything works
3. ✅ **Try Basic Pipeline**: Run `medical_nlp_pipeline.py`
4. ✅ **Explore Notebook**: Open `medical_nlp_demo.ipynb`
5. ✅ **Read Documentation**: Check `README.md` and `TECHNICAL_QA.md`
6. ✅ **Customize**: Adapt code for your specific use case

---

## Getting Help

- **Documentation**: See `README.md` for detailed documentation
- **Technical Q&A**: See `TECHNICAL_QA.md` for in-depth technical answers
- **Code Comments**: All code is extensively commented
- **Examples**: Check the Jupyter notebook for interactive examples

---

## Quick Reference

### Key Files
- `medical_nlp_pipeline.py` - Main pipeline implementation
- `advanced_medical_nlp.py` - Advanced features with BioBERT
- `medical_nlp_demo.ipynb` - Interactive Jupyter notebook
- `requirements.txt` - Python dependencies
- `README.md` - Full documentation
- `TECHNICAL_QA.md` - Technical deep-dive
- `QUICKSTART.md` - This file

### Key Commands
```bash
# Install
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run
python medical_nlp_pipeline.py
python advanced_medical_nlp.py
jupyter notebook medical_nlp_demo.ipynb

# Test
python test_installation.py
```

---

**Happy Coding! 🩺💻**
