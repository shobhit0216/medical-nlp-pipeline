from medical_nlp_pipeline import MedicalNLPPipeline
import json

# Initialize
pipeline = MedicalNLPPipeline()

# Your custom medical conversation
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
print("ANALYZING YOUR MEDICAL TRANSCRIPT")
print("="*70)

# 1. Extract medical entities
print("\n📋 MEDICAL ENTITIES:")
entities = pipeline.extract_medical_entities(my_transcript)
for entity_type, values in entities.items():
    if values:
        print(f"  {entity_type}: {', '.join(values)}")

# 2. Generate summary
print("\n📊 MEDICAL SUMMARY:")
summary = pipeline.generate_medical_summary(my_transcript)
print(json.dumps(summary, indent=2))

# 3. Analyze sentiment
print("\n💭 PATIENT SENTIMENT ANALYSIS:")
patient_statements = [
    "I've had a terrible headache for three days now.",
    "I'm worried it might be serious.",
    "Thank you doctor, that's reassuring."
]
for statement in patient_statements:
    result = pipeline.analyze_sentiment(statement)
    print(f"\n  Statement: '{statement[:50]}...'")
    print(f"  Sentiment: {result['Sentiment']} (Intent: {result['Intent']})")

# 4. Generate SOAP note
print("\n📝 SOAP NOTE:")
soap = pipeline.generate_soap_note(my_transcript)
print(json.dumps(soap, indent=2))

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)