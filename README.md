# AI-Based Signature Detection and Comparison

## Project Overview
An AI-powered signature detection and comparison project developed to identify signatures in documents and evaluate their similarity. The solution explores Generative AI models to automate signature verification, particularly for documents containing signatures in different languages and writing styles.

## How It Works
1. **Document Input:** Upload documents containing handwritten signatures.
2. **Signature Detection:** Identify and extract signature regions from the uploaded documents.
3. **Signature Comparison:** Attempt to compare extracted signatures to determine whether they belong to the same signer.
4. **Result Analysis:** Evaluate the detection and comparison results to assess signature matching accuracy.

## Technologies Used
- Python
- Google Vertex AI (Gemini)
- Ollama (LLM Integration)
- Image Processing
- Generative AI

## Model Experimentation
- Initially experimented with Ollama for signature detection and comparison.
- Explored Google Vertex AI to improve signature analysis and comparison.
- Vertex AI provided better results for signature detection across documents containing different languages.
- Signature detection achieved approximately 70% accuracy during testing.

## Challenges
