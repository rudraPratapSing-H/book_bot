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

def main():
    vectorstore, parent_chunks = load_resources()
    if not vectorstore:
        return

    print("\n=== RAG Test Interface ===")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("\nEnter your query: ").strip()
            if query.lower() in ["exit", "quit"]:
                break
            
            if not query:
                continue

            print(f"\nSearching for: '{query}'...")
            
            results = vectorstore.similarity_search(query, k=50)
            print(f"\nFound {len(results)} results:\n")

            # Rerank with CrossEncoder
            top_docs = rerank_chunks(query, results, top_k=3)

            complete_context = ""
            for i, doc in enumerate(top_docs):
                print(f"--- Top {i+1} ---")
                print(f"Content (Child Chunk): {doc.page_content[:200]}...")
                print(f"Metadata: {doc.metadata}")
                parent_id = doc.metadata.get("parent_id")
                if parent_id and parent_id in parent_chunks:
                    print(f"Parent Chunk ID: {parent_id}")
                    parent_content = parent_chunks[parent_id]
                    print(f"Parent Chunk Preview: {parent_content[:100]}...")
                    complete_context += parent_content + "\n\n"
                else:
                    print("Parent Chunk: Not found or no ID")
                print("-" * 50)
            if complete_context: 
                print(complete_context)
                ai_response = llm.invoke(prompt.format_prompt(context=complete_context, question=query).to_string())
                print(f"AI Response: {ai_response}")   
                # checking hallucination 
                hallucination_check(ai_response, query, top_docs)
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
