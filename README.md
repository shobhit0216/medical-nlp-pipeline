# 🩺 Physician Notetaker - Medical NLP Pipeline
# 🩺 Medical NLP Pipeline

[![GitHub stars](https://img.shields.io/github/stars/shobhit0216/medical-nlp-pipeline?style=social)](https://github.com/shobhit0216/medical-nlp-pipeline/stargazers)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive AI system for **medical transcription, NLP-based summarization, and sentiment analysis** with SOAP note generation capabilities.

## 📋 Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Components](#components)
- [Approach & Methodology](#approach--methodology)
- [Results](#results)
- [Future Improvements](#future-improvements)

## ✨ Features

### 1. **Medical NLP Summarization**
- ✅ Named Entity Recognition (NER) for symptoms, treatments, diagnoses, and prognosis
- ✅ Automated text summarization into structured medical reports
- ✅ Medical keyword extraction with clinical relevance scoring
- ✅ Support for temporal information extraction

### 2. **Sentiment & Intent Analysis**
- ✅ Patient sentiment classification (Anxious, Neutral, Reassured)
- ✅ Intent detection (Seeking reassurance, Reporting symptoms, etc.)
- ✅ Transformer-based models (BERT/DistilBERT/ClinicalBERT)
- ✅ Confidence scoring for predictions

### 3. **SOAP Note Generation**
- ✅ Automated conversion of transcripts to SOAP format
- ✅ Intelligent section mapping (Subjective, Objective, Assessment, Plan)
- ✅ Clinical readability optimization
- ✅ JSON output for easy integration

### 4. **Advanced Features**
- ✅ BioBERT integration for medical-specific NER
- ✅ Fine-tuning capabilities for custom datasets
- ✅ ClinicalBERT for healthcare-specific sentiment analysis
- ✅ Extensible architecture for additional models

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────┐
│              Medical Transcript Input               │
└────────────────────┬────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
    ┌────▼────┐           ┌─────▼─────┐
    │ spaCy   │           │Transformers│
    │  NER    │           │   Models   │
    └────┬────┘           └─────┬─────┘
         │                      │
         │   ┌──────────────────┘
         │   │
    ┌────▼───▼────┐
    │   Medical   │
    │  Entities   │
    └────┬────────┘
         │
    ┌────▼────────────────────────────┐
    │  Structured Output Generation   │
    │  ├─ Medical Summary (JSON)      │
    │  ├─ Sentiment Analysis          │
    │  ├─ Keyword Extraction          │
    │  └─ SOAP Note                   │
    └─────────────────────────────────┘
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip package manager
- (Optional) CUDA-enabled GPU for faster processing

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd physician-notetaker
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Install required packages
pip install --upgrade pip
pip install -r requirements.txt

# Download spaCy language model
python -m spacy download en_core_web_sm

# Optional: Download medical-specific models
pip install scispacy
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_sm-0.5.1.tar.gz
```

### Step 4: Verify Installation

```bash
python -c "import spacy; import transformers; print('Installation successful!')"
```

## 📦 Dependencies

Create a `requirements.txt` file with:

```txt
spacy>=3.5.0
transformers>=4.30.0
torch>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
pandas>=2.0.0
jupyter>=1.0.0
ipython>=8.14.0
```

## 💻 Usage

### Basic Usage

```python
from medical_nlp_pipeline import MedicalNLPPipeline, process_transcript

# Initialize the pipeline
pipeline = MedicalNLPPipeline()

# Your transcript
transcript = """
Physician: Good morning, Ms. Jones. How are you feeling today?
Patient: I'm doing better, but I still have some discomfort.
...
"""

# Process the transcript
process_transcript(transcript)
```

### Running the Complete Pipeline

```bash
# Run the main pipeline
python medical_nlp_pipeline.py

# Run the advanced pipeline with fine-tuning
python advanced_medical_nlp.py
```

### Using Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook

# Open medical_nlp_demo.ipynb
```

## 🔧 Components

### 1. Medical NLP Pipeline (`medical_nlp_pipeline.py`)

**Core Features:**
- Pattern-based entity extraction
- spaCy NER integration
- Medical keyword identification
- Structured summary generation

**Methods:**
```python
# Extract medical entities
entities = pipeline.extract_medical_entities(transcript)

# Generate medical summary
summary = pipeline.generate_medical_summary(transcript)

# Extract keywords
keywords = pipeline.extract_keywords(transcript)

# Analyze sentiment
sentiment = pipeline.analyze_sentiment(patient_statement)

# Generate SOAP note
soap_note = pipeline.generate_soap_note(transcript)
```

### 2. Advanced Medical NLP (`advanced_medical_nlp.py`)

**Advanced Features:**
- BioBERT/ClinicalBERT integration
- Fine-tuning capabilities
- Custom dataset training
- Advanced sentiment classification

**Methods:**
```python
# Initialize with BioBERT
pipeline = AdvancedMedicalNLP(use_biobert=True)

# Fine-tune sentiment model
model, tokenizer = pipeline.fine_tune_sentiment_model(
    train_texts, train_labels,
    epochs=3, batch_size=8
)

# Predict sentiment
result = pipeline.predict_sentiment(text, tokenizer, model)
```

## 🎯 Approach & Methodology

### 1. Named Entity Recognition

**Approach:**
- **Hybrid Method**: Combining pattern matching with spaCy NER
- **Pattern Matching**: Regex-based extraction for medical terms
- **spaCy NER**: Pre-trained models for general entity recognition
- **BioBERT (Advanced)**: Medical domain-specific transformer model

**Why This Approach:**
- Pattern matching ensures high precision for known medical terms
- spaCy provides context-aware entity recognition
- BioBERT offers state-of-the-art medical entity extraction

**Handling Ambiguous/Missing Data:**
1. **Confidence Scoring**: Each extraction includes confidence metrics
2. **Context Analysis**: Use surrounding text to infer missing information
3. **Default Values**: Provide reasonable defaults for critical fields
4. **Validation**: Cross-reference extracted entities for consistency
5. **User Feedback Loop**: Flag uncertain extractions for review

### 2. Text Summarization

**Approach:**
- **Extractive Summarization**: Identify key medical facts
- **Template-Based**: Map to structured medical report format
- **Rule-Based Logic**: Clinical guidelines for information prioritization

**Pre-trained Models:**
- **Primary**: Custom rule-based system optimized for medical notes
- **Alternative**: BioBERT for contextualized medical understanding
- **Future**: Fine-tuned T5 or BART on medical summarization datasets

### 3. Sentiment Analysis

**Approach:**
- **Transfer Learning**: Start with pre-trained BERT/DistilBERT
- **Fine-tuning**: Adapt to medical context with domain data
- **Multi-class Classification**: Anxious, Neutral, Reassured

**Model Selection:**
```python
# Base Model (Demo)
model = "distilbert-base-uncased-finetuned-sst-2-english"

# Medical-Specific (Production)
model = "bvanaken/ClinicalBERT"

# Research-Grade (Best Performance)
model = "dmis-lab/biobert-base-cased-v1.1"
```

**Fine-tuning BERT for Medical Sentiment:**

```python
# 1. Prepare Dataset
class MedicalSentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(texts, truncation=True, padding=True)
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

# 2. Training Configuration
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    learning_rate=2e-5,
    warmup_steps=500,
    weight_decay=0.01
)

# 3. Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)
trainer.train()
```

**Recommended Datasets:**
- **MedDRA**: Medical terminology dictionary
- **i2b2**: Clinical notes dataset
- **MIMIC-III**: ICU patient records (requires approval)
- **BioBERT Dataset**: Biomedical literature
- **Custom**: Annotated physician-patient conversations

### 4. SOAP Note Generation

**Approach:**
- **Section Classification**: ML-based identification of SOAP components
- **Information Extraction**: Entity mapping to appropriate sections
- **Template Generation**: Structured formatting with clinical standards

**Techniques:**
1. **Rule-Based**:
   - Pattern matching for section indicators
   - Keyword-based classification
   - Fast and interpretable

2. **Deep Learning**:
   - Sequence-to-sequence models (T5, BART)
   - Fine-tuned on SOAP note datasets
   - Better generalization

**Improving Accuracy:**
1. **Data Augmentation**: Synthetic SOAP note generation
2. **Active Learning**: Iterative refinement with expert feedback
3. **Ensemble Methods**: Combine rule-based and ML approaches
4. **Post-processing**: Clinical validation rules
5. **Context Windows**: Larger transformer contexts (4096+ tokens)

## 📊 Results

### Sample Output

#### 1. Medical Entity Extraction
```json
{
  "symptoms": ["Neck Pain", "Back Pain", "Head Impact", "Discomfort"],
  "diagnosis": ["Whiplash Injury"],
  "treatment": ["10 Physiotherapy Sessions", "Painkillers"],
  "temporal_info": ["September 1st", "12:30", "four weeks", "six months"]
}
```

#### 2. Structured Medical Summary
```json
{
  "Patient_Name": "Ms. Jones",
  "Symptoms": ["Neck pain", "Back pain", "Head impact"],
  "Diagnosis": "Whiplash injury",
  "Treatment": ["10 physiotherapy sessions", "Painkillers"],
  "Current_Status": "Occasional backache",
  "Prognosis": "Full recovery expected within six months"
}
```

#### 3. Sentiment Analysis
```json
{
  "Sentiment": "Reassured",
  "Intent": "Expressing relief",
  "Confidence": 0.95
}
```

#### 4. SOAP Note
```json
{
  "Subjective": {
    "Chief_Complaint": "Neck and back pain",
    "History_of_Present_Illness": "Patient had a car accident..."
  },
  "Objective": {
    "Physical_Exam": "Full range of motion...",
    "Observations": "Patient appears in normal health..."
  },
  "Assessment": {
    "Diagnosis": "Whiplash injury and lower back strain",
    "Severity": "Mild, improving"
  },
  "Plan": {
    "Treatment": "Continue physiotherapy as needed...",
    "Follow_Up": "Patient to return if pain worsens..."
  }
}
```

## 🚀 Future Improvements

### Short-term
- [ ] Integration with electronic health records (EHR)
- [ ] Real-time audio transcription support
- [ ] Multi-language support
- [ ] Cloud deployment (AWS/Azure/GCP)
- [ ] REST API development

### Medium-term
- [ ] Active learning pipeline for continuous improvement
- [ ] Integration with medical ontologies (SNOMED CT, ICD-10)
- [ ] Automated medical coding
- [ ] Differential diagnosis suggestions
- [ ] Patient history integration

### Long-term
- [ ] Multimodal analysis (audio + text + images)
- [ ] Predictive analytics for patient outcomes
- [ ] Clinical decision support system
- [ ] Automated treatment plan generation
- [ ] Integration with telemedicine platforms

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact

For questions or feedback, please contact:
- Email: [your-email@example.com]
- GitHub: [your-github-username]

## 🙏 Acknowledgments

- **spaCy**: Industrial-strength NLP
- **Hugging Face**: Transformer models and tools
- **BioBERT**: Medical domain pre-training
- **ClinicalBERT**: Healthcare-specific language model

---

**Note**: This system is designed for educational and research purposes. Always consult with healthcare professionals for medical decisions.
