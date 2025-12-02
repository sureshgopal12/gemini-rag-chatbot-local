import os
import glob
from dotenv import load_dotenv
from pypdf import PdfReader  # <--- CHANGED: Using local parser
from google import genai
import chromadb

# --- SETUP ---
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Connect to Gemini
client = genai.Client(api_key=GEMINI_API_KEY)

# Initialize ChromaDB (Persistent)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="rag_collection")

# --- FUNCTIONS ---

def get_embeddings(text):
    """Generates embedding using Gemini"""
    # Safety check for empty text
    if not text or len(text.strip()) < 10:
        return None
        
    try:
        result = client.models.embed_content(
            model="text-embedding-004",
            contents=text
        )
        return result.embeddings[0].values
    except Exception as e:
        print(f"Error embedding chunk: {e}")
        return None

def extract_text_from_pdf(pdf_path):
    """Extracts text LOCALLY using pypdf (No Internet needed)"""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=1000, overlap=100):
    """Splits text into chunks"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

def process_pdfs():
    # Find all PDFs in the data folder
    # NOTE: Changed folder name to 'documents' to match your error log
    pdf_files = glob.glob("documents/*.pdf") 
    
    if not pdf_files:
        print("❌ No PDFs found in 'documents/' folder.")
        return

    print(f"Found {len(pdf_files)} PDFs. Processing locally...")

    for pdf_path in pdf_files:
        print(f"Parsing: {pdf_path}")
        
        # 1. Extract Text Locally
        full_text = extract_text_from_pdf(pdf_path)
        print(f"  - Extracted {len(full_text)} characters.")
        
        # 2. Chunk Text
        chunks = chunk_text(full_text)
        print(f"  - Created {len(chunks)} chunks.")

        # 3. Embed and Save
        count = 0
        for i, chunk in enumerate(chunks):
            vector = get_embeddings(chunk)
            
            if vector: # Only add if embedding succeeded
                unique_id = f"{os.path.basename(pdf_path)}_{i}"
                
                collection.add(
                    ids=[unique_id],
                    embeddings=[vector],
                    documents=[chunk],
                    metadatas=[{"source": pdf_path}]
                )
                count += 1
                print(f"Saved chunk {i+1}/{len(chunks)}", end="\r")
            
        print(f"\nFinished {pdf_path}. Successfully saved {count} chunks.\n")

if __name__ == "__main__":
    process_pdfs()
    print("✅ Ingestion Complete! Database saved to ./chroma_db")