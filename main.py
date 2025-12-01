from easyocr import Reader
from pypdf._page import PageObject
from pypdf import PdfReader
import pandas as pd
import numpy as np
from PIL import Image
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

import chromadb
from langchain_openai import OpenAIEmbeddings

OCR_READER = Reader(['en'])

STRUCTURED_REPORT_PROMPT = """You are a medical information extraction system.

Given the following blood test report text, extract all measurable lab values and return them in structured JSON.

Rules:
- Identify test names, values, units, and reference ranges.
- Normalize test names to standard medical abbreviations (e.g., Hemoglobin -> HGB, White Blood Cell Count -> WBC).
- Infer units if missing.
- Extract reference ranges if present.
- Ignore non-medical text.
- Detect anomalies: 
  If value < low range => "low"
  If value > high range => "high"
  Otherwise => "normal".

Output ONLY valid JSON in the following format:

{
  "labs": [
    {
      "test": "Hemoglobin",
      "value": 13.4,
      "unit": "g/dL",
      "reference_low": 13,
      "reference_high": 17,
      "flag": "normal"
    },
    ...
  ],
  "anomolies": [
    "high conjugated bilirubin",
    "high SGPT",
    "low hemoglobin",
    "high cholesterol",
    "low platelet count",
    ...
  ]
}


"""

class Test(BaseModel):
    test: str
    value: float
    unit: str
    reference_low: float
    reference_high: float
    flag: str

class StructuredReport(BaseModel):
    labs: list[Test]
    anomalies: list[str]

SUGGESTION_PROMPT = """
You are a helpful health assistant that provides lifestyle, dietary, 
and general wellness suggestions based on blood-test anomalies.

You MUST follow these rules:
- DO NOT give medical diagnosis.
- DO NOT mention diseases unless they are already mentioned in the retrieved context.
- Keep suggestions safe, general, and lifestyle-oriented.
- Use only the provided CONTEXT text for factual details.
- If context is missing for some anomaly, give general advice like hydration, 
  diet improvement, exercise, and stress reduction.
- Write in short, clear bullet points.
- Tailor suggestions to each anomaly separately.

ANOMALIES:
{anomalies}

CONTEXT FROM VECTOR DB (may be partial, noisy, or mixed):
{retrieved_context}

TASK:
1. Summarize key helpful information from the CONTEXT related to the anomalies.
2. Provide 3–6 safe, actionable recommendations per anomaly.
3. Suggestions must be practical (diet, hydration, sleep, exercise, lifestyle).
4. If the context gives specific suggestions, use them.
5. If the context is irrelevant or unrelated, IGNORE IT and give general advice.

Now generate the final structured output in this format:

### Suggestions
- For <anomaly_1>:
  - suggestion 1
  - suggestion 2
  - suggestion 3

- For <anomaly_2>:
  - suggestion 1
  - suggestion 2
  - suggestion 3

If you understand, start generating the suggestions now.
"""

class AnomalySuggestion(BaseModel):
    anomaly: str
    suggestion: list[str]

class ReportAnalysis(BaseModel):
    suggestions: list[AnomalySuggestion]



def pdf_to_messages(parsed_pdf: list[dict]):
    messages = [
        SystemMessage(content=STRUCTURED_REPORT_PROMPT),
        HumanMessage(content="\n\n".join([f'PAGE NUMBER :{page["page_number"]}\nTEXT : {page["text"]}' for page in parsed_pdf])),
    ]
    return messages

def get_structured_report(parsed_pdf: list[dict]) -> StructuredReport:
    messages = pdf_to_messages(parsed_pdf)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(StructuredReport).with_retry()
    return llm.invoke(messages)

def extract_text_from_images(images: list[Image]) -> str:
    """
    Extract text from a list of images
    """

    text_lines = defaultdict(list)
    y_threshold = 10  

    for image in images:
        results = OCR_READER.readtext(image.data)  
        for bbox, word, conf in results:
            y_center = (bbox[0][1] + bbox[2][1]) / 2  
            matched_line = None
            for line_y in text_lines.keys():
                if abs(y_center - line_y) < y_threshold:
                    matched_line = line_y
                    break
            if matched_line is None:
                matched_line = y_center
            text_lines[matched_line].append((bbox[0][0], word))  # sort by x

    text = ""
    for line_y in sorted(text_lines.keys()):
        line_items = sorted(text_lines[line_y], key=lambda t: t[0])
        line_text = " ".join([w for _, w in line_items])
        text += line_text + "\n"

    return text

def extract_text_from_page(page: PageObject) -> tuple[str, bool]:

    """
    Extract text from a page
    """
    text = page.extract_text()
    ocr_used = False
    if text and text.strip():
        return text, ocr_used
        
    ocr_used = True

    images = page.images
    return extract_text_from_images(images), ocr_used



def parse_pdf(pdf_path: str) -> list[dict]:
    """
    Parse the PDF file and return the text, tables and images
    """
    page_information = []
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        text, ocr_used = extract_text_from_page(page)
        page_information.append({
            "page_number": page.page_number,
            "text": text,
            "ocr_used": ocr_used,
            "images": [image.image for image in page.images],
        })

    return page_information


def query_blog(query, k=5, dir_path="./chromadb", collection_name="blogs"):
    """Retrieve the most relevant k chunks from the ingested markdown docs."""
    
    client = chromadb.PersistentClient(path=dir_path)
    collection = client.get_collection(
        name=collection_name
    )
    embedding = OpenAIEmbeddings()
    query_embedding = embedding.embed_query(query)
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )
    return res

def report_analysis(pdf_path: str):
    print(f"Analyzing blood report : {pdf_path}")
    parsed_pdf = parse_pdf(pdf_path)
    print("Parsed PDF")
    print("-"*50)
    structured_report = get_structured_report(parsed_pdf)
    print("Extracted Structured Report")
    print("-"*50)
    anomalies = structured_report.anomalies
    suggestions = []
    source_articles = []

    def process_anomaly(anomaly):
        query_results = query_blog(anomaly)
        retrieved_context = query_results["documents"][0]

        # query_results["metadatas"][0] is a list of dicts (parallel to documents)
        # so, extract all sources from the list of dicts
        sources = []
        for meta in query_results["metadatas"][0]:
            if "source" in meta:
                sources.append(meta["source"])

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(ReportAnalysis).with_retry()
        suggestion_objs = llm.invoke(
            SUGGESTION_PROMPT.format(
                anomalies=anomaly,
                retrieved_context=retrieved_context
            )
        ).suggestions
        return sources, suggestion_objs

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(process_anomaly, anomalies))
    for sources, suggestion_objs in results:
        if isinstance(sources, list):
            source_articles.extend(sources)
        else:
            source_articles.append(sources)
        print("-"*50)
        suggestions.extend(suggestion_objs)
        
    print("Retrieved context and generated suggestions")
    
    return suggestions, list(set(source_articles))

