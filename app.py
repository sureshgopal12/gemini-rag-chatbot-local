import os
from dotenv import load_dotenv
import chromadb
from google import genai

# --- SETUP ---
# 1. Load API Key
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not found in .env file")
    exit()

# 2. Connect to Gemini
print("Connecting to Gemini...")
client = genai.Client(api_key=GEMINI_API_KEY)

# 3. Connect to the EXISTING Database
# We point to the same folder where ingest.py saved the data
db_path = "./chroma_db"
if not os.path.exists(db_path):
    print(f"Error: Database folder '{db_path}' not found. Run ingest.py first.")
    exit()

print("Loading database...")
chroma_client = chromadb.PersistentClient(path=db_path)
collection = chroma_client.get_collection(name="rag_collection")

# --- FUNCTIONS ---

def get_query_embedding(text):
    """
    Turns your question into numbers using the SAME model as the ingestion script.
    """
    try:
        result = client.models.embed_content(
            model="text-embedding-004",
            contents=text,
            config={"task_type": "RETRIEVAL_QUERY"} # Tells Gemini this is a search question
        )
        return result.embeddings[0].values
    except Exception as e:
        print(f"Error connecting to Google: {e}")
        return None

def query_rag(question):
    # 1. Embed the user's question
    query_vector = get_query_embedding(question)
    
    if not query_vector:
        return "I couldn't connect to the AI to process your question. Please check your internet."

    # 2. Search ChromaDB for the 3 most relevant chunks
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3 
    )
    
    # 3. Combine results into a context string
    # Chroma returns a list of lists, so we access [0]
    retrieved_docs = results['documents'][0]
    
    if not retrieved_docs:
        return "I couldn't find any relevant information in the PDF."

    context_text = "\n\n".join(retrieved_docs)

    # 4. Create the Prompt for Gemini
    prompt = f"""
    You are a helpful assistant. Answer the user's question based ONLY on the context provided below.
    If the answer is not in the context, say "I don't know based on this document."

    CONTEXT FROM PDF:
    {context_text}

    USER QUESTION:
    {question}
    """

    # 5. Generate Answer
    # We use gemini-1.5-flash because it is fast and free
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    
    return response.text

# --- MAIN LOOP ---
if __name__ == "__main__":
    print("\n" + "="*40)
    print("🤖 RAG AI Ready! Type 'exit' to quit.")
    print("="*40 + "\n")
    
    while True:
        user_input = input("Ask a question about your PDF: ")
        
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        
        if not user_input.strip():
            continue
        
        print("\nThinking...", end="\r")
        
        try:
            answer = query_rag(user_input)
            print(f"\nAI ANSWER:\n{answer}\n")
            print("-" * 40)
        except Exception as e:
            print(f"An error occurred: {e}")