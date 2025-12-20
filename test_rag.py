import os

import json
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from sentence_transformers import CrossEncoder

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_CHILD_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index_agentic_child")
PARENT_CHUNKS_PATH = os.path.join(BASE_DIR, "parent_chunks.json")

prompt = ChatPromptTemplate.from_template('''
    "system", "You are a helpful assistant that provides information based on the provided documents.",
    "user", "Based on the following context, answer the question:\n\n{context}\n\nQuestion: {question}",
    "constraint", "If the answer is not contained within the context, respond with 'I don't know.'",
''')

llm = OllamaLLM(model="llama3.1:8b")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def load_resources():
    print("Loading resources...")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    
    if not os.path.exists(FAISS_CHILD_INDEX_PATH):
        print(f"Error: FAISS index not found at {FAISS_CHILD_INDEX_PATH}")
        return None, None

    try:
        vectorstore = FAISS.load_local(
            FAISS_CHILD_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        print(f"Error loading FAISS index: {e}")
        return None, None
    
    parent_chunks = {}
    if os.path.exists(PARENT_CHUNKS_PATH):
        with open(PARENT_CHUNKS_PATH, "r", encoding="utf-8") as f:
            parent_chunks = json.load(f)
    else:
        print(f"Warning: Parent chunks file not found at {PARENT_CHUNKS_PATH}")
            
    return vectorstore, parent_chunks

def rerank_chunks(query, docs, top_k=3):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = cross_encoder.predict(pairs)
    # Pair each doc with its score
    scored_docs = list(zip(docs, scores))
    # Sort by score descending
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    # Return top_k docs
    return [doc for doc, score in scored_docs[:top_k]]

def hallucination_check(response, query, docs):
    prompt = ChatPromptTemplate.from_template('''
        "system", "You are an expert fact-checker.",
         "human", "Given the following response: '{response}', the original question: '{question}', and the provided documents: '{documents}', determine if the response is supported by the documents. Respond with 'Supported' or 'Not Supported'.",
    ''')
    
    check_prompt = prompt.format_prompt(
        response=response,
        question=query,
        documents=docs
    ).to_string()   

    llm_response = llm.invoke(check_prompt)
    print(f"Hallucination Check: {llm_response}")

def load_parent_chunks():
    """Load parent chunks from JSON file."""
    parent_chunks = {}
    if os.path.exists(PARENT_CHUNKS_PATH):
        with open(PARENT_CHUNKS_PATH, "r", encoding="utf-8") as f:
            parent_chunks = json.load(f)
    return parent_chunks

def search_all_faiss_folders(query, top_k_per_folder=50):
    """
    Search for similarity in every folder inside faiss_index_agentic_child.
    Returns top_k_per_folder results from each folder.
    """
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    all_results = []
    
    # Check if base FAISS path exists
    if not os.path.exists(FAISS_CHILD_INDEX_PATH):
        print(f"Error: FAISS index directory not found at {FAISS_CHILD_INDEX_PATH}")
        return []
    
    # Iterate through all subdirectories
    for folder_name in os.listdir(FAISS_CHILD_INDEX_PATH):
        folder_path = os.path.join(FAISS_CHILD_INDEX_PATH, folder_name)
        
        # Skip if it's not a directory
        if not os.path.isdir(folder_path):
            continue
        
        try:
            print(f"Searching in folder: {folder_name}")
            # Load FAISS index from this folder
            vectorstore = FAISS.load_local(
                folder_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
            
            # Search for similarity
            results = vectorstore.similarity_search(query, k=top_k_per_folder)
            print(f"  Found {len(results)} results from {folder_name}")
            all_results.extend(results)
            
        except Exception as e:
            print(f"  Error loading FAISS index from {folder_name}: {e}")
            continue
    
    return all_results

def main():
    """Main RAG pipeline function."""
    # Get user query
    query = input("Enter your question: ").strip()
    
    if not query:
        print("Error: Please provide a question.")
        return
    
    print("\n" + "="*80)
    print(f"Question: {query}")
    print("="*80 + "\n")
    
    # Step 1: Search all FAISS folders and collect top 50 from each
    print("Step 1: Searching all FAISS indexes...")
    all_docs = search_all_faiss_folders(query, top_k_per_folder=50)
    
    if not all_docs:
        print("No documents found. Please ensure FAISS indexes are created.")
        return
    
    print(f"Total documents retrieved: {len(all_docs)}\n")
    
    # Step 2: Rerank all documents and get top 5
    print("Step 2: Reranking documents to get top 5...")
    top_5_docs = rerank_chunks(query, all_docs, top_k=5)
    print(top_5_docs)
    print(f"Selected top 5 documents for context\n")
    
    # Step 3: Load parent chunks and retrieve full context
    print("Step 3: Loading parent chunks...")
    parent_chunks = load_parent_chunks()
    
    context_parts = []
    for doc in top_5_docs:
        parent_id = doc.metadata.get("parent_id", "unknown")
        parent_content = parent_chunks.get(parent_id, f"[Content for {parent_id} not found]")
        context_parts.append(f"Document (from {doc.metadata.get('pdf_name', 'unknown')}):\n{parent_content}\n")
    
    full_context = "\n---\n".join(context_parts)
    
    # Step 4: Send to LLM
    print("Step 4: Generating response from LLM...\n")
    
    # Create a properly formatted prompt
    rag_prompt = ChatPromptTemplate.from_template('''You are a helpful assistant that provides information based on the provided documents.

Context from documents:
{context}

Question: {question}

Instructions:
- Answer based solely on the provided context
- If the answer is not in the context, respond with "I don't know."
- Provide clear and concise answers
- Cite which document your answer comes from when relevant

Answer:''')
    
    # Format and invoke LLM
    formatted_prompt = rag_prompt.format(context=full_context, question=query)
    response = llm.invoke(formatted_prompt)
    
    print("Response from LLM:")
    print("-" * 80)
    print(response)
    print("-" * 80)
    
    # Step 5: Optional hallucination check
    print("\nStep 5: Performing hallucination check...")
    check_prompt = ChatPromptTemplate.from_template('''You are an expert fact-checker.

Given the following response: "{response}"
Original question: "{question}"
Provided documents: "{documents}"

Determine if the response is supported by the documents. Respond with only "Supported" or "Not Supported" followed by a brief explanation.''')
    
    check_formatted = check_prompt.format(
        response=response,
        question=query,
        documents=full_context[:500] + "..." if len(full_context) > 500 else full_context
    )
    
    hallucination_result = llm.invoke(check_formatted)
    print(f"Hallucination Check Result: {hallucination_result}\n")
   
if __name__ == "__main__":
    main()
