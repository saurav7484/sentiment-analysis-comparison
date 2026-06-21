## 1. VADER (Lexicon & Rule-based)
"""
It is built specifically for social media and informal language. 
It outputs a dictionary containing negative (neg), neutral (neu), and positive (pos)
fractions, along with a compound score normalized between [-1.0, +1.0].
"""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize the analyzer
analyzer = SentimentIntensityAnalyzer()

reviews = [
    "The camera is great, but the battery life is a complete joke.",
    "The customer support team resolved my issue in under 5 minutes! AMAZING!!",
    "I enjoy coding, but debugging can be frustrating.",
    "This laptop is the bomb, literally changed my workflow."
]

print("--- VADER SENTIMENT RESULTS ---")
for review in reviews:
    scores = analyzer.polarity_scores(review)
    print(f"\nReview: '{review}'")
    print(f"Scores: {scores}")
    print(f"Overall Compound: {scores['compound']}")

## 2. Textblob (Lexicon/Rule-based with Subjectivity)
"""
Textblob calculates Polarity (ranging from -1.0 to +1.0) and Subjectivity 
(ranging from 0.0 to 1.0, where 1.0 is completely opinion-based)
"""
from textblob import TextBlob

reviews = [
    "The camera is great, but the battery life is a complete joke.",
    "The customer support team resolved my issue in under 5 minutes! AMAZING!!",
    "I enjoy coding, but debugging can be frustrating.",
    "This laptop is the bomb, literally changed my workflow."
]

print("--- TEXTBLOB SENTIMENT RESULTS ---")
for review in reviews:
    blob = TextBlob(review)
    sentiment = blob.sentiment
    print(f"\nReview: '{review}'")
    print(f"Polarity: {sentiment.polarity:.2f} | Subjectivity: {sentiment.subjectivity:.2f}")

## 3. Hugging Face Transformers (Deep Learning Contextual Approach)
"""
Using a pre-trained Transformer pipeline requires no labels. It looks at the sentence bidrectionally
to calculate the mathematical certainty (probability) of a label.
"""

from transformers import pipeline

# Load a classic, reliable sentiment pipeline
# By default, this uses DistilBERT fine-tuned on the SST-2 dataset

classifier = pipeline("sentiment-analysis", model = "distilbert-base-uncased-finetuned-sst-2-english")

reviews = [
    "The camera is great, but the battery life is a complete joke.",
    "The customer support team resolved my issue in under 5 minutes! AMAZING!!",
    "I enjoy coding, but debugging can be frustrating.",
    "This laptop is the bomb, literally changed my workflow."
]

print("--- TRANSFORMERS SENTIMENT ANALYSIS ---")
outputs = classifier(reviews)

for review, output in zip(reviews, outputs):
    print(f"\nReview: '{review}'")
    print(f"Predicted label: {output['label']} | Confidence/Probability: {output['score']:.4f}")

## 4. spaCy (Leveraging Pipeline Extensions)

"""
Because core spaCy focuses on structural linguistics (syntax, grammar, entity recognition),
it relies on wrappers to extract sentiment. Below is how you natively register TextBlob directly
into your automated spaCy execution pipeline.
"""
import spacy
from spacytextblob.spacytextblob import SpacyTextBlob

# Load spaCy's small english framework
nlp = spacy.load("en_core_web_sm")

# Add the Textblob analyzer component into the spaCy pipeline topology
nlp.add_pipe("spacytextblob")

reviews = [
    "The camera is great, but the battery life is a complete joke.",
    "The customer support team resolved my issue in under 5 minutes! AMAZING!!",
    "I enjoy coding, but debugging can be frustrating.",
    "This laptop is the bomb, literally changed my workflow."
]

print("--- SPACY PIPELINE RESULTS---")
for review in reviews:
    doc = nlp(review)
    # The extension populates custom attributes under the ._. container
    print(f"\nReview: '{review}'")
    print(f"Pipeline Polarity: {doc._.blob.polarity:.2f} | Subjectivity: {doc._.blob.subjectivity:.2f}")


## 5. Put it all together: Unsupervised Triangulation Script

"""
Since we do not have target labels, the safest way to audit our data is stitch these
predictions together into a Pandas DataFrame to isolate cross-library disagreement.
"""
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from transformers import pipeline

# Initialize our components
vader_analyzer = SentimentIntensityAnalyzer()
hf_classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Our raw unlabelled customer dataset
dataset = [
    "The camera is great, but the battery life is a complete joke.",
    "The customer support team resolved my issue in under 5 minutes! AMAZING!!",
    "I enjoy coding, but debugging can be frustrating.",
    "This laptop is the bomb, literally changed my workflow.",
    "The product arrived on time.",  # Neutral anchor
]

processed_data = []

for review in dataset:
    # 1. Get VADER Compound
    vader_score = vader_analyzer.polarity_scores(review)['compound']
    
    # 2. Get TextBlob Polarity
    blob_score = TextBlob(review).sentiment.polarity
    
    # 3. Get Transformer Probability (scaled to act like polarity: negative is towards -1, positive towards +1)
    hf_out = hf_classifier(review)[0]
    hf_score = hf_out['score'] if hf_out['label'] == 'POSITIVE' else -hf_out['score']
    
    processed_data.append({
        "Review": review,
        "VADER_Compound": vader_score,
        "TextBlob_Polarity": blob_score,
        "Transformer_Score": hf_score
    })

# Convert to DataFrame for analytical scanning
df = pd.DataFrame(processed_data)

# Display the evaluation summary
print("\n--- UNSUPERVISED CROSS-LIBRARY AUDIT VIEW ---")
print(df.to_string(index=False))

# Calculate absolute variation to find red flags programmatically
df['Variance'] = df[['VADER_Compound', 'TextBlob_Polarity', 'Transformer_Score']].var(axis=1)
red_flags = df[df['Variance'] > 0.4]

if not red_flags.empty:
    print("\n⚠️ RED FLAGS IDENTIFIED (Libraries widely disagreed on these):")
    print(red_flags[['Review', 'Variance']].to_string(index=False))