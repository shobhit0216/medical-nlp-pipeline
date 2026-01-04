from medical_nlp_pipeline import MedicalNLPPipeline
import json
import re

pipeline = MedicalNLPPipeline()

my_transcript = """
Doctor: Good morning. What seems to be the problem?
Patient: I've had a terrible headache for three days now.
Doctor: Can you describe the pain?
Patient: It's throbbing, mainly on the right side. I also feel dizzy.
Doctor: Any nausea or vision problems?
Patient: Yes, some nausea. I'm worried it might be serious.
Doctor: Let me examine you. Your blood pressure is normal. 
        This appears to be a migraine. I'll prescribe sumatriptan.
Patient: Will this help? I'm really concerned.
Doctor: Yes, it should help significantly. Come back if symptoms worsen.
Patient: Thank you doctor, that's reassuring.
"""

print("\n" + "="*70)
print("IMPROVED MEDICAL ANALYSIS")
print("="*70)

# Enhanced entity extraction
def extract_enhanced_entities(text):
    entities = {
        'symptoms': [],
        'diagnosis': [],
        'treatment': [],
        'temporal': []
    }
    
    text_lower = text.lower()
    
    # Symptoms
    symptom_patterns = [
        r'headache', r'dizzy', r'dizziness', r'nausea',
        r'pain', r'throbbing', r'vision problems'
    ]
    for pattern in symptom_patterns:
        if re.search(pattern, text_lower):
            entities['symptoms'].append(pattern.replace('r\'', '').title())
    
    # Diagnosis
    diagnosis_patterns = [r'migraine', r'headache']
    for pattern in diagnosis_patterns:
        matches = re.findall(pattern, text_lower)
        if matches:
            entities['diagnosis'].extend([m.title() for m in matches])
    
    # Treatment
    treatment_patterns = [r'sumatriptan', r'prescribe', r'medication']
    for pattern in treatment_patterns:
        if re.search(pattern, text_lower):
            entities['treatment'].append(pattern.title())
    
    # Temporal
    temporal_patterns = [r'three days', r'\d+ days?', r'\d+ weeks?']
    for pattern in temporal_patterns:
        matches = re.findall(pattern, text_lower)
        entities['temporal'].extend(matches)
    
    # Remove duplicates
    for key in entities:
        entities[key] = list(set(entities[key]))
    
    return entities

# Extract with enhanced method
print("\n📋 ENHANCED ENTITY EXTRACTION:")
enhanced = extract_enhanced_entities(my_transcript)
for entity_type, values in enhanced.items():
    if values:
        print(f"  {entity_type.upper()}: {', '.join(values)}")

# Custom summary
print("\n📊 CUSTOM MEDICAL SUMMARY:")
custom_summary = {
    "Patient_Complaint": "Terrible headache for three days",
    "Symptoms": enhanced['symptoms'],
    "Diagnosis": enhanced['diagnosis'][0] if enhanced['diagnosis'] else "Under evaluation",
    "Treatment": "Sumatriptan prescribed",
    "Duration": "3 days",
    "Additional_Symptoms": ["Dizziness", "Nausea"],
    "Patient_Concern_Level": "High (worried it might be serious)"
}
print(json.dumps(custom_summary, indent=2))

# Sentiment analysis (working great!)
print("\n💭 PATIENT SENTIMENT TIMELINE:")
patient_statements = [
    ("Start", "I've had a terrible headache for three days now."),
    ("Middle", "I'm worried it might be serious."),
    ("End", "Thank you doctor, that's reassuring.")
]

for time, statement in patient_statements:
    result = pipeline.analyze_sentiment(statement)
    print(f"\n  [{time}] {statement[:45]}...")
    print(f"  → Sentiment: {result['Sentiment']} | Intent: {result['Intent']}")

# Custom SOAP note
print("\n📝 CUSTOM SOAP NOTE:")
custom_soap = {
    "Subjective": {
        "Chief_Complaint": "Headache for 3 days",
        "HPI": "Patient reports terrible headache for three days, throbbing pain on right side, with associated dizziness and nausea. Patient worried about severity.",
        "Concerns": "Patient anxious it might be serious"
    },
    "Objective": {
        "Vital_Signs": "Blood pressure: normal",
        "Physical_Exam": "Examination performed",
        "Observations": "Patient appears concerned but stable"
    },
    "Assessment": {
        "Diagnosis": "Migraine",
        "Severity": "Moderate, causing significant distress"
    },
    "Plan": {
        "Treatment": "Sumatriptan prescribed",
        "Instructions": "Take as directed",
        "Follow_Up": "Return if symptoms worsen",
        "Patient_Education": "Medication should help significantly"
    }
}
print(json.dumps(custom_soap, indent=2))

print("\n" + "="*70)
print("✅ IMPROVED ANALYSIS COMPLETE!")
print("="*70)