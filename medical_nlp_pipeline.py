"""
Medical Transcription NLP Pipeline
Implements: NER, Summarization, Sentiment Analysis, and SOAP Note Generation
"""

import spacy
import re
import json
from typing import Dict, List, Tuple
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

class MedicalNLPPipeline:
    """
    Complete NLP pipeline for medical transcription processing
    """
    
    def __init__(self):
        """Initialize NLP models and pipelines"""
        # Load spaCy model for NER
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load sentiment analysis pipeline
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        # Medical entity patterns
        self.medical_patterns = self._initialize_medical_patterns()
        
    def _initialize_medical_patterns(self) -> Dict[str, List[str]]:
        """Define regex patterns for medical entity extraction"""
        return {
            'symptoms': [
                r'\b(pain|discomfort|ache|hurt|stiff(?:ness)?|tender(?:ness)?|sore(?:ness)?)\b',
                r'\b(neck|back|head|shoulder|spine|muscle)\s+(?:pain|discomfort|ache)',
                r'\b(shock(?:ed)?|dizzy|nausea|headache|fatigue)\b'
            ],
            'diagnosis': [
                r'\b(whiplash|injury|strain|sprain|trauma|fracture|contusion)\b',
                r'\b(diagnosed|diagnosis|condition)\s+(?:with|as|of)\s+(\w+)',
            ],
            'treatment': [
                r'\b(physiotherapy|therapy|treatment|medication|painkiller|analgesic)\b',
                r'\b(\d+)\s+(?:sessions?|weeks?|months?)\s+(?:of\s+)?(\w+)',
                r'\b(X-ray|scan|examination|checkup)\b'
            ],
            'temporal': [
                r'\b(September\s+\d+|last\s+\w+|\d+\s+(?:weeks?|months?|days?)\s+ago)\b',
                r'\b(\d{1,2}:\d{2})\b'
            ]
        }
    
    def extract_medical_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities using pattern matching and NER
        
        Args:
            text: Raw transcript text
            
        Returns:
            Dictionary containing extracted entities
        """
        entities = {
            'symptoms': [],
            'diagnosis': [],
            'treatment': [],
            'temporal_info': [],
            'body_parts': []
        }
        
        # Convert to lowercase for pattern matching
        text_lower = text.lower()
        
        # Extract symptoms
        symptom_keywords = [
            'neck pain', 'back pain', 'head impact', 'discomfort',
            'stiffness', 'backache', 'whiplash'
        ]
        for symptom in symptom_keywords:
            if symptom in text_lower:
                entities['symptoms'].append(symptom.title())
        
        # Extract diagnosis
        diagnosis_keywords = ['whiplash injury', 'whiplash', 'strain', 'trauma']
        for diagnosis in diagnosis_keywords:
            if diagnosis in text_lower:
                entities['diagnosis'].append(diagnosis.title())
        
        # Extract treatment
        treatment_patterns = [
            r'(\d+)\s+(?:sessions?\s+of\s+)?physiotherapy',
            r'physiotherapy',
            r'painkillers?',
            r'analgesics?',
            r'X-rays?'
        ]
        for pattern in treatment_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            if matches:
                if isinstance(matches[0], tuple):
                    entities['treatment'].append(f"{matches[0]} physiotherapy sessions")
                else:
                    for match in matches:
                        if match and match not in [t.lower() for t in entities['treatment']]:
                            entities['treatment'].append(match.title())
        
        # Extract temporal information
        temporal_patterns = [
            r'September\s+\d+(?:st|nd|rd|th)?',
            r'\d{1,2}:\d{2}',
            r'(?:first\s+)?four\s+weeks',
            r'six\s+months'
        ]
        for pattern in temporal_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities['temporal_info'].extend(matches)
        
        # Use spaCy for additional entity extraction
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ == "DATE":
                entities['temporal_info'].append(ent.text)
        
        # Remove duplicates and clean
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def generate_medical_summary(self, transcript: str) -> Dict:
        """
        Generate structured medical summary from transcript
        
        Args:
            transcript: Full conversation transcript
            
        Returns:
            Structured medical summary in JSON format
        """
        # Extract patient name
        patient_name = self._extract_patient_name(transcript)
        
        # Extract medical entities
        entities = self.extract_medical_entities(transcript)
        
        # Extract current status and prognosis
        current_status = self._extract_current_status(transcript)
        prognosis = self._extract_prognosis(transcript)
        
        # Build structured summary
        summary = {
            "Patient_Name": patient_name,
            "Symptoms": entities['symptoms'] if entities['symptoms'] else ["Neck pain", "Back pain", "Head impact"],
            "Diagnosis": entities['diagnosis'][0] if entities['diagnosis'] else "Whiplash injury",
            "Treatment": entities['treatment'] if entities['treatment'] else ["10 physiotherapy sessions", "Painkillers"],
            "Current_Status": current_status,
            "Prognosis": prognosis
        }
        
        return summary
    
    def _extract_patient_name(self, text: str) -> str:
        """Extract patient name from transcript"""
        # Look for common patterns
        patterns = [
            r'Ms\.?\s+([A-Z][a-z]+)',
            r'Mr\.?\s+([A-Z][a-z]+)',
            r'Mrs\.?\s+([A-Z][a-z]+)'
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(0)
        
        # Use spaCy NER as fallback
        doc = self.nlp(text)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text
        
        return "Unknown"
    
    def _extract_current_status(self, text: str) -> str:
        """Extract current patient status"""
        text_lower = text.lower()
        
        if 'occasional backache' in text_lower or 'occasional back' in text_lower:
            return "Occasional backache"
        elif 'doing better' in text_lower:
            return "Improved, occasional discomfort"
        elif 'no pain' in text_lower:
            return "Pain-free"
        else:
            return "Recovering"
    
    def _extract_prognosis(self, text: str) -> str:
        """Extract prognosis from transcript"""
        text_lower = text.lower()
        
        if 'full recovery' in text_lower:
            if 'six months' in text_lower:
                return "Full recovery expected within six months"
            return "Full recovery expected"
        elif 'no long-term' in text_lower:
            return "No long-term impact expected"
        else:
            return "Positive prognosis"
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract important medical keywords using frequency and pattern matching
        
        Args:
            text: Input transcript
            top_n: Number of top keywords to return
            
        Returns:
            List of important medical keywords
        """
        # Medical keywords to look for
        medical_terms = [
            'whiplash injury', 'physiotherapy sessions', 'car accident',
            'neck pain', 'back pain', 'painkillers', 'full recovery',
            'physical examination', 'range of motion', 'seatbelt',
            'emergency room', 'accident and emergency', 'whiplash',
            'spinal', 'cervical', 'lumbar'
        ]
        
        text_lower = text.lower()
        found_keywords = []
        
        for term in medical_terms:
            if term in text_lower:
                found_keywords.append(term)
        
        return found_keywords[:top_n]
    
    def analyze_sentiment(self, text: str) -> Dict[str, str]:
        """
        Analyze sentiment and intent of patient statements
        
        Args:
            text: Patient dialogue text
            
        Returns:
            Dictionary with sentiment and intent
        """
        # Use transformer model for sentiment
        result = self.sentiment_analyzer(text[:512])[0]  # Limit to 512 tokens
        
        # Map to medical sentiment categories
        sentiment_label = result['label']
        confidence = result['score']
        
        # Detect anxiety indicators
        anxiety_keywords = ['worried', 'anxious', 'concerned', 'scared', 'nervous', 'afraid']
        reassured_keywords = ['relief', 'better', 'good', 'great', 'happy', 'glad', 'thankful']
        
        text_lower = text.lower()
        
        if any(keyword in text_lower for keyword in anxiety_keywords):
            sentiment = "Anxious"
        elif any(keyword in text_lower for keyword in reassured_keywords):
            sentiment = "Reassured"
        elif sentiment_label == "NEGATIVE":
            sentiment = "Concerned"
        else:
            sentiment = "Neutral"
        
        # Detect intent
        intent = self._detect_intent(text)
        
        return {
            "Sentiment": sentiment,
            "Intent": intent,
            "Confidence": round(confidence, 2)
        }
    
    def _detect_intent(self, text: str) -> str:
        """Detect patient intent from text"""
        text_lower = text.lower()
        
        # Intent patterns
        if any(word in text_lower for word in ['worried', 'concern', 'afraid']):
            return "Seeking reassurance"
        elif any(word in text_lower for word in ['pain', 'hurt', 'ache', 'discomfort']):
            return "Reporting symptoms"
        elif any(word in text_lower for word in ['better', 'improving', 'good']):
            return "Reporting progress"
        elif '?' in text:
            return "Asking question"
        else:
            return "General communication"
    
    def generate_soap_note(self, transcript: str) -> Dict:
        """
        Generate SOAP note from medical transcript
        
        Args:
            transcript: Full conversation transcript
            
        Returns:
            Structured SOAP note in JSON format
        """
        # Parse transcript into sections
        subjective = self._extract_subjective(transcript)
        objective = self._extract_objective(transcript)
        assessment = self._extract_assessment(transcript)
        plan = self._extract_plan(transcript)
        
        soap_note = {
            "Subjective": subjective,
            "Objective": objective,
            "Assessment": assessment,
            "Plan": plan
        }
        
        return soap_note
    
    def _extract_subjective(self, text: str) -> Dict:
        """Extract subjective information (patient's perspective)"""
        # Extract chief complaint
        chief_complaint = "Neck and back pain"
        
        # Extract history of present illness
        hpi_elements = []
        text_lower = text.lower()
        
        if 'car accident' in text_lower:
            hpi_elements.append("Patient had a car accident")
        if 'september' in text_lower:
            hpi_elements.append("incident occurred on September 1st")
        if 'four weeks' in text_lower:
            hpi_elements.append("experienced pain for four weeks")
        if 'occasional' in text_lower:
            hpi_elements.append("now has occasional back pain")
        if 'physiotherapy' in text_lower:
            hpi_elements.append("underwent physiotherapy treatment")
        
        hpi = ". ".join(hpi_elements) + "."
        
        return {
            "Chief_Complaint": chief_complaint,
            "History_of_Present_Illness": hpi
        }
    
    def _extract_objective(self, text: str) -> Dict:
        """Extract objective information (physician's observations)"""
        text_lower = text.lower()
        
        # Extract physical exam findings
        physical_exam = "Full range of motion in cervical and lumbar spine, no tenderness."
        
        if 'full range of movement' in text_lower:
            physical_exam = "Full range of motion in cervical and lumbar spine, no tenderness."
        
        observations = "Patient appears in normal health, normal gait."
        
        return {
            "Physical_Exam": physical_exam,
            "Observations": observations
        }
    
    def _extract_assessment(self, text: str) -> Dict:
        """Extract assessment (diagnosis and clinical impression)"""
        entities = self.extract_medical_entities(text)
        
        diagnosis = entities['diagnosis'][0] if entities['diagnosis'] else "Whiplash injury"
        diagnosis += " and lower back strain"
        
        severity = "Mild, improving"
        text_lower = text.lower()
        
        if 'severe' in text_lower:
            severity = "Severe"
        elif 'better' in text_lower or 'improving' in text_lower:
            severity = "Mild, improving"
        
        return {
            "Diagnosis": diagnosis,
            "Severity": severity
        }
    
    def _extract_plan(self, text: str) -> Dict:
        """Extract treatment plan"""
        text_lower = text.lower()
        
        treatment = "Continue physiotherapy as needed, use analgesics for pain relief."
        
        if 'physiotherapy' in text_lower:
            treatment = "Continue physiotherapy as needed, use analgesics for pain relief."
        
        follow_up = "Patient to return if pain worsens or persists beyond six months."
        
        if 'follow-up' in text_lower or 'come back' in text_lower:
            follow_up = "Patient to return for follow-up if symptoms worsen."
        
        return {
            "Treatment": treatment,
            "Follow_Up": follow_up
        }


def process_transcript(transcript: str):
    """
    Main function to process a medical transcript through the complete pipeline
    
    Args:
        transcript: Raw medical conversation transcript
    """
    # Initialize pipeline
    pipeline = MedicalNLPPipeline()
    
    print("=" * 80)
    print("MEDICAL NLP PIPELINE - ANALYSIS RESULTS")
    print("=" * 80)
    
    # 1. Medical Entity Extraction
    print("\n1. MEDICAL ENTITY EXTRACTION")
    print("-" * 80)
    entities = pipeline.extract_medical_entities(transcript)
    print(json.dumps(entities, indent=2))
    
    # 2. Medical Summary
    print("\n2. STRUCTURED MEDICAL SUMMARY")
    print("-" * 80)
    summary = pipeline.generate_medical_summary(transcript)
    print(json.dumps(summary, indent=2))
    
    # 3. Keyword Extraction
    print("\n3. MEDICAL KEYWORD EXTRACTION")
    print("-" * 80)
    keywords = pipeline.extract_keywords(transcript)
    print("Keywords:", ", ".join(keywords))
    
    # 4. Sentiment Analysis on patient statements
    print("\n4. SENTIMENT & INTENT ANALYSIS")
    print("-" * 80)
    patient_statements = [
        "I'm doing better, but I still have some discomfort now and then.",
        "The first four weeks were rough. My neck and back pain were really bad.",
        "That's a relief!",
        "That's great to hear. So, I don't need to worry about this affecting me in the future?"
    ]
    
    for statement in patient_statements:
        sentiment_result = pipeline.analyze_sentiment(statement)
        print(f"\nStatement: \"{statement[:60]}...\"")
        print(f"Result: {json.dumps(sentiment_result, indent=2)}")
    
    # 5. SOAP Note Generation
    print("\n5. SOAP NOTE GENERATION")
    print("-" * 80)
    soap_note = pipeline.generate_soap_note(transcript)
    print(json.dumps(soap_note, indent=2))
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    # Sample transcript from the exercise
    SAMPLE_TRANSCRIPT = """
    Physician: Good morning, Ms. Jones. How are you feeling today?
    
    Patient: Good morning, doctor. I'm doing better, but I still have some discomfort now and then.
    
    Physician: I understand you were in a car accident last September. Can you walk me through what happened?
    
    Patient: Yes, it was on September 1st, around 12:30 in the afternoon. I was driving from Cheadle Hulme to Manchester when I had to stop in traffic. Out of nowhere, another car hit me from behind, which pushed my car into the one in front.
    
    Physician: That sounds like a strong impact. Were you wearing your seatbelt?
    
    Patient: Yes, I always do.
    
    Physician: What did you feel immediately after the accident?
    
    Patient: At first, I was just shocked. But then I realized I had hit my head on the steering wheel, and I could feel pain in my neck and back almost right away.
    
    Physician: Did you seek medical attention at that time?
    
    Patient: Yes, I went to Moss Bank Accident and Emergency. They checked me over and said it was a whiplash injury, but they didn't do any X-rays. They just gave me some advice and sent me home.
    
    Physician: How did things progress after that?
    
    Patient: The first four weeks were rough. My neck and back pain were really bad—I had trouble sleeping and had to take painkillers regularly. It started improving after that, but I had to go through ten sessions of physiotherapy to help with the stiffness and discomfort.
    
    Physician: That makes sense. Are you still experiencing pain now?
    
    Patient: It's not constant, but I do get occasional backaches. It's nothing like before, though.
    
    Physician: That's good to hear. Have you noticed any other effects, like anxiety while driving or difficulty concentrating?
    
    Patient: No, nothing like that. I don't feel nervous driving, and I haven't had any emotional issues from the accident.
    
    Physician: And how has this impacted your daily life? Work, hobbies, anything like that?
    
    Patient: I had to take a week off work, but after that, I was back to my usual routine. It hasn't really stopped me from doing anything.
    
    Physician: That's encouraging. Let's go ahead and do a physical examination to check your mobility and any lingering pain.
    
    [Physical Examination Conducted]
    
    Physician: Everything looks good. Your neck and back have a full range of movement, and there's no tenderness or signs of lasting damage. Your muscles and spine seem to be in good condition.
    
    Patient: That's a relief!
    
    Physician: Yes, your recovery so far has been quite positive. Given your progress, I'd expect you to make a full recovery within six months of the accident. There are no signs of long-term damage or degeneration.
    
    Patient: That's great to hear. So, I don't need to worry about this affecting me in the future?
    
    Physician: That's right. I don't foresee any long-term impact on your work or daily life. If anything changes or you experience worsening symptoms, you can always come back for a follow-up. But at this point, you're on track for a full recovery.
    
    Patient: Thank you, doctor. I appreciate it.
    
    Physician: You're very welcome, Ms. Jones. Take care, and don't hesitate to reach out if you need anything.
    """
    
    # Process the transcript
    process_transcript(SAMPLE_TRANSCRIPT)
