import re

import os
import json
import pymupdf4llm
from pathlib import Path
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_text_splitters import MarkdownTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
import uuid

FAISS_CHILD_INDEX_PATH = "faiss_index_agentic_child"
PARENT_CHUNKS_PATH = "parent_chunks.json"

def generate_unique_address():
    return "addr-" + str(uuid.uuid4())


embeddings = OllamaEmbeddings(model="mxbai-embed-large")
semantic_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=95)
# Initialize LLM
llm = OllamaLLM(model="llama3.1:8b")


def custom_split_on_bold_and_words(text):
    
    pattern = r"\*\*.{4,}\*\*(?!\n+\*\*)"  # Matches '**' followed by 5+ words, not followed by another '*'

    matches = list(re.finditer(pattern, text))
    if not matches:
        return [text]
    splits = []
    last_idx = 0
    for m in matches:
        idx = m.start()
        if idx > last_idx:
            splits.append(text[last_idx:idx])
        last_idx = idx

    if last_idx < len(text):
        splits.append(text[last_idx:])
    return [s.strip() for s in splits if s.strip()]

def give_metadata(text):
    """
    Analyzes text using LLM to extract therapeutic metadata.
    """
    prompt = f"""You are an expert taxonomist for self-help literature. Your goal is to categorize content so it can be retrieved for specific therapeutic or coaching interventions.

Analyze the provided text and extract metadata into a JSON format. Strictly follow these scoring rules:

Actionability: 1 is pure theory/story; 10 is a numbered list of imperative steps.

Rhetorical Mode: "Anecdote" if it describes a past event/story. "Exercise" if it asks the user to do something. "Principle" if it explains a concept.

User Prompt: TEXT TO ANALYZE: "" {text} ""

Return the metadata in the following JSON format: {{ "origional_text": {text},"rhetorical_mode": "Anecdote" | "Principle" | "Exercise", "actionability_score": Integer (1-10), "emotional_tone": "Empathetic" | "Authoritative" | "Scientific" | "Urgent", "target_problem": [List of 1-3 specific user pain points, e.g. "Procrastination"], "intended_outcome": [List of 1-3 specific goals, e.g. "Focus"], "time_commitment": "String" (e.g. "5 mins", "Daily", "N/A"), "keywords": [List of keywords] }}
Rules for actionability scoring:
        - 1-3 (Passive): Pure theory, history, stories, or definitions (e.g., "Dopamine is a chemical...").
        - 4-6 (Conceptual): Explains a mechanism or strategy but gives no direct command (e.g., "Habits follow a 4-step loop...").
        - 7-8 (Strategic): Suggests a specific method or rule (e.g., "Use the Two-Minute Rule...").
        - 9-10 (Imperative): Explicit, step-by-step instructions using command verbs (e.g., "Step 1: Write this down...").
Only return the JSON object, no other text. Do not include unescaped newlines in strings.
"""
    
    try:
        print("Generating metadata...")
        response = llm.invoke(prompt)
        print(f"\n--- RAW LLM RESPONSE ---\n{response}\n------------------------\n")
        
        # Clean up response to ensure it's valid JSON
        cleaned_response = response.strip()
        if cleaned_response.startswith("```json"):
            cleaned_response = cleaned_response[7:]
        elif cleaned_response.startswith("```"): # Handle generic code block
            cleaned_response = cleaned_response[3:]
            
        if cleaned_response.endswith("```"):
            cleaned_response = cleaned_response[:-3]
            
        cleaned_response = cleaned_response.strip()
        
        # Use strict=False to allow control characters inside strings (common with LLMs)
        return json.loads(cleaned_response, strict=False)
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON Decode Error: {e}")
        print(f"Failed content: '{cleaned_response}'")
        return None
    except Exception as e:
        print(f"Error generating metadata: {e}")
        return None

def convert_pdfs_to_arkdown():
    
    script_dir = Path(__file__).parent
    books_dir = script_dir / "books"
    output_dir = script_dir / "books_md"
    
   
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
        print(f"Created output directory: {output_dir}")
        
    if not books_dir.exists():
        print(f"Error: Books directory not found at {books_dir}")
        return

    
    pdf_files = list(books_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in the books directory.")
        return

    print(f"Found {len(pdf_files)} PDF files. Starting conversion...")

    for pdf_path in pdf_files:
        try:
            print(f"Processing: {pdf_path.name}")
            
           
            md_text = pymupdf4llm.to_markdown(str(pdf_path))
            
           
            md_filename = pdf_path.stem + ".md"
            md_path = output_dir / md_filename
            
           
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_text)
                
            print(f"✅ Saved: {md_filename}")
            
        except Exception as e:
            print(f"❌ Error converting {pdf_path.name}: {str(e)}")

    print("\nConversion complete!")

def split_markdown_files_save_to_vs(append=False):
    script_dir = Path(__file__).parent
    books_md_dir = script_dir / "books_md"
    
    if not books_md_dir.exists():
        print(f"Error: Markdown directory not found at {books_md_dir}")
        convert_pdfs_to_arkdown()
        if not books_md_dir.exists():
            print(f"Error: Markdown directory still not found at {books_md_dir} after conversion attempt.")
            return

    md_files = list(books_md_dir.glob("*.md"))
    
    if not md_files:
        print("No Markdown files found.")
        return

    custom_headers = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
        ("######", "Header 6"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=custom_headers,strip_headers=True)
    
    final_documents_child = []
    chunk_store = {}
    
    for md_file in md_files:
        print(f"Splitting {md_file.name}...")
        # Extract PDF name from markdown filename (remove .md extension)
        pdf_name = md_file.stem + ".pdf"
        
        with open(md_file, "r", encoding="utf-8") as f:
            file_content = f.read()
            
        splits = markdown_splitter.split_text(file_content)

        with open("TEST", "w", encoding="utf-8") as f:
            for split in splits:
                split.metadata = {"source_file": md_file.name, "pdf_name": pdf_name}
                # Use custom splitter: split on '**' followed by more than 4 words
                f.write("="*100 + "\n")
                chunks = custom_split_on_bold_and_words(split.page_content)
                for chunk in chunks:
                    semantic_subchunks = semantic_splitter.split_text(chunk)
                    for subchunk in semantic_subchunks:
                      
                      unique_id = generate_unique_address()
                      chunk_store[unique_id] = subchunk
                      # chunk is a string here, so we can't set metadata on it directly
                    
                      f.write("-"*50 + "\n")
                    
                    
                      sm_chunks = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=500).split_text(subchunk)
                      for sm_chunk in sm_chunks:
                        f.write("-."*20 + "\n")
                        f.write(sm_chunk + "\n\n")
                        # Create a Document object for the child chunk
                        doc = Document(page_content=sm_chunk, metadata={"source_file": md_file.name, "pdf_name": pdf_name, "parent_id": unique_id})
                        final_documents_child.append(doc)

        print(f"Completed splitting {md_file.name}. Generated {len(final_documents_child)} child chunks so far.")
    if PARENT_CHUNKS_PATH:
        os.makedirs(os.path.dirname(PARENT_CHUNKS_PATH), exist_ok=True)

    with open(PARENT_CHUNKS_PATH, "w", encoding="utf-8") as f:
          json.dump(chunk_store, f, indent=4)
    print(f"Saved {len(chunk_store)} parent chunks to {PARENT_CHUNKS_PATH}")

    # Create/Update FAISS index after processing all files
    if final_documents_child:
        if append and os.path.exists(FAISS_CHILD_INDEX_PATH):
            print("\nLoading existing FAISS index to append new vectors...")
            vectorstore = FAISS.load_local(FAISS_CHILD_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
            vectorstore.add_documents(final_documents_child)
        else:
            print("\nCreating new FAISS index from documents...")
            vectorstore = FAISS.from_documents(final_documents_child, embeddings)

        # Save the created index to disk
        vectorstore.save_local(FAISS_CHILD_INDEX_PATH)
        print(f"\n✅ FAISS index created and saved successfully at: {FAISS_CHILD_INDEX_PATH}")
        
  
        

if __name__ == "__main__":
   

    split_markdown_files_save_to_vs()
