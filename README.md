# Blood Test Analysis

A comprehensive tool for analyzing blood test reports using OCR, LLM-based extraction, and vector database retrieval to provide personalized health suggestions.

## Project Structure

This repository contains three main components:

### 📓 Analysis Notebook
- **File**: `blood_test_analysis.ipynb`
- **Purpose**: Contains the exploratory analysis and development work for blood test report processing
- **Use Case**: For experimentation, debugging, and understanding the analysis pipeline

### 🔧 Main Script
- **File**: `main.py`
- **Purpose**: Core analysis engine that processes PDF blood test reports
- **Key Functions**:
  - `parse_pdf()`: Extracts text from PDF files using OCR when needed
  - `get_structured_report()`: Uses LLM to extract structured lab values and anomalies
  - `report_analysis()`: Main function that orchestrates the full analysis pipeline
  - `query_blog()`: Retrieves relevant health information from the vector database

### 🌐 Streamlit Application
- **File**: `app.py`
- **Purpose**: User-friendly web interface for uploading and analyzing blood test reports
- **Features**:
  - PDF upload interface
  - Automatic report analysis
  - Display of detected medical issues
  - Personalized suggestions for each anomaly
  - Source article references

## How It Works

1. **PDF Processing**: Extracts text from blood test report PDFs using OCR (EasyOCR) when direct text extraction fails
2. **Structured Extraction**: Uses GPT-4o-mini to extract lab values, reference ranges, and identify anomalies
3. **Context Retrieval**: Queries a ChromaDB vector database containing health blog articles for relevant information
4. **Suggestion Generation**: Generates personalized lifestyle and dietary suggestions based on detected anomalies

## Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

Then open your browser to the URL shown in the terminal (typically `http://localhost:8501`).

### Using the Script Directly

```python
from main import report_analysis

suggestions, source_articles = report_analysis("path/to/blood_report.pdf")
```

## Dependencies

Key dependencies include:
- `streamlit` - Web application framework
- `easyocr` - OCR for text extraction from images
- `pypdf` - PDF processing
- `langchain-openai` - LLM integration
- `chromadb` - Vector database for semantic search
- `pydantic` - Data validation
- `pandas`, `numpy` - Data processing
- `PIL` - Image processing

## Data

- `data/blogs/` - Contains markdown files with health-related blog articles used for context retrieval
- `data/*.pdf` - Sample blood test report PDFs
- `chromadb/` - Persistent ChromaDB vector database storage

## Notes

- Requires OpenAI API key for LLM functionality
- The vector database should be pre-populated with health blog articles
- OCR processing may take time for scanned documents

## Key Challenges, Assumptions, and Improvement Ideas

### Challenges

**Parsing Different PDF Formats**
- The primary challenge is handling the wide variety of PDF formats used by different laboratories and healthcare providers. Blood test reports can vary significantly in:
  - Layout and structure (tabular vs. free-form text)
  - Text encoding (some PDFs have embedded text, others are scanned images)
  - Reference range formats (different units, age/gender-specific ranges)
  - Test name variations (abbreviations, full names, different naming conventions)
- The current implementation uses OCR as a fallback when direct text extraction fails, but complex table structures and multi-column layouts can still pose extraction challenges.

### Assumptions

The system makes several key assumptions:

1. **PDF Language**: Assumes all PDFs are in English (OCR reader is configured for English only)
2. **Reference Ranges**: Assumes reference ranges are either present in the PDF or can be inferred by the LLM. Anomaly detection relies on comparing values against these ranges
3. **Test Name Normalization**: Assumes the LLM can successfully normalize test names to standard medical abbreviations (e.g., "Hemoglobin" → "HGB")
4. **Unit Inference**: Assumes missing units can be inferred by the LLM based on test names and context
5. **Vector Database**: Assumes the ChromaDB collection "blogs" exists and is pre-populated with relevant health articles
6. **Anomaly Detection Logic**: Assumes simple comparison (value < low range or value > high range) is sufficient for anomaly detection
7. **API Availability**: Assumes OpenAI API is accessible and has sufficient rate limits/quota
8. **Context Quality**: Assumes the vector database will return relevant context for each anomaly query

### Improvement Ideas

**Agent-Based Architecture with Conversation Support**
- Transform the current pipeline into an agent-based system where the existing functions (`parse_pdf`, `get_structured_report`, `query_blog`, `report_analysis`) become tools that an AI agent can use
- Enable conversation-based interactions where users can:
  - Ask follow-up questions about specific test results
  - Request more detailed explanations for anomalies
  - Get clarification on suggestions
  - Compare results across multiple reports
  - Discuss lifestyle changes and track progress over time
- The agent would orchestrate tool calls based on user queries, maintaining conversation context and providing a more interactive, personalized experience
- This would move beyond the current one-shot analysis to support ongoing health monitoring and dialogue

