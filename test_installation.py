#!/usr/bin/env python3
"""
Quick Test Script for Medical NLP Pipeline
Run this to verify your installation is working correctly
"""

import sys

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def test_imports():
    """Test if all required packages are installed"""
    print("\n[1/5] Testing package imports...")
    
    required_packages = {
        'spacy': 'spaCy',
        'transformers': 'Transformers',
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas'
    }
    
    failed = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - NOT INSTALLED")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("   Run: pip install -r requirements.txt")
        return False
    
    print("✅ All packages installed successfully")
    return True

def test_spacy_model():
    """Test if spaCy model is downloaded"""
    print("\n[2/5] Testing spaCy model...")
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        
        # Test with sample text
        doc = nlp("Patient has neck pain and back pain.")
        print(f"   ✅ Model loaded successfully")
        print(f"   ✅ Processed {len(doc)} tokens")
        return True
    except OSError:
        print("   ❌ spaCy model 'en_core_web_sm' not found")
        print("   Run: python -m spacy download en_core_web_sm")
        return False
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

def test_transformers():
    """Test if transformers pipeline works"""
    print("\n[3/5] Testing Transformers...")
    try:
        from transformers import pipeline
        
        # Create a simple sentiment classifier
        classifier = pipeline(
            'sentiment-analysis',
            model='distilbert-base-uncased-finetuned-sst-2-english'
        )
        
        # Test it
        result = classifier("This is working great!")[0]
        
        print(f"   ✅ Pipeline created successfully")
        print(f"   ✅ Test result: {result['label']} (confidence: {result['score']:.2f})")
        return True
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

def test_medical_pipeline_basic():
    """Test basic medical NLP pipeline"""
    print("\n[4/5] Testing Medical NLP Pipeline (Basic)...")
    try:
        from medical_nlp_pipeline import MedicalNLPPipeline
        
        # Initialize pipeline
        pipeline = MedicalNLPPipeline()
        print("   ✅ Pipeline initialized")
        
        # Test entity extraction
        test_text = "Patient reports severe neck pain and back discomfort for two weeks. Prescribed painkillers."
        entities = pipeline.extract_medical_entities(test_text)
        
        print(f"   ✅ Entity extraction working")
        print(f"      - Found {len(entities['symptoms'])} symptoms")
        print(f"      - Found {len(entities['treatment'])} treatments")
        
        # Test sentiment analysis
        sentiment = pipeline.analyze_sentiment("I'm feeling much better now")
        print(f"   ✅ Sentiment analysis working")
        print(f"      - Detected sentiment: {sentiment['Sentiment']}")
        
        return True
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_output_generation():
    """Test if pipeline can generate all required outputs"""
    print("\n[5/5] Testing Output Generation...")
    try:
        from medical_nlp_pipeline import MedicalNLPPipeline
        import json
        
        pipeline = MedicalNLPPipeline()
        
        sample_transcript = """
        Doctor: How are you feeling?
        Patient: I have neck pain for three days.
        Doctor: I'll prescribe painkillers.
        """
        
        # Test medical summary
        summary = pipeline.generate_medical_summary(sample_transcript)
        print("   ✅ Medical summary generated")
        
        # Test keyword extraction
        keywords = pipeline.extract_keywords(sample_transcript)
        print(f"   ✅ Keywords extracted: {len(keywords)} keywords")
        
        # Test SOAP note
        soap = pipeline.generate_soap_note(sample_transcript)
        print("   ✅ SOAP note generated")
        
        # Verify structure
        required_keys = ['Subjective', 'Objective', 'Assessment', 'Plan']
        for key in required_keys:
            if key in soap:
                print(f"      - {key} section present")
        
        return True
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print_section("MEDICAL NLP PIPELINE - INSTALLATION TEST")
    print("This script will verify your installation is working correctly.")
    
    # Run all tests
    tests = [
        ("Package Imports", test_imports),
        ("spaCy Model", test_spacy_model),
        ("Transformers", test_transformers),
        ("Medical Pipeline", test_medical_pipeline_basic),
        ("Output Generation", test_output_generation)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            print(f"\n❌ Unexpected error in {name}: {e}")
            results.append(False)
    
    # Print summary
    print_section("TEST SUMMARY")
    
    passed = sum(results)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}")
    
    if all(results):
        print("\n🎉 SUCCESS! All tests passed.")
        print("\nYou're ready to use the Medical NLP Pipeline!")
        print("\nNext steps:")
        print("  1. Run: python medical_nlp_pipeline.py")
        print("  2. Or open: medical_nlp_demo.ipynb in Jupyter")
        print("  3. Read: QUICKSTART.md for more information")
        return 0
    else:
        print("\n⚠️  ATTENTION: Some tests failed.")
        print("\nPlease fix the issues above and run this test again.")
        print("\nCommon solutions:")
        print("  - Install packages: pip install -r requirements.txt")
        print("  - Download spaCy model: python -m spacy download en_core_web_sm")
        print("  - Check QUICKSTART.md for troubleshooting")
        return 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
