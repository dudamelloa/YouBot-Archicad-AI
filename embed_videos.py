import os
import re
import time
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# --- CONFIGURATION ---
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "chatbot-transcripts")
FILE_PATH = "transcripts.txt" 

def upload_transcripts():
    # 1. Connect to Pinecone and CLEAR old index (to avoid duplicates)
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    
    print(f"🧹 Checking index '{INDEX_NAME}'...")
    if INDEX_NAME in [i.name for i in pc.list_indexes()]:
        print("🗑️ Deleting old index to clear data...")
        pc.delete_index(INDEX_NAME)
        time.sleep(5) # Wait for deletion
    
    # Recreate clean index
    print("🆕 Creating new index...")
    pc.create_index(
        name=INDEX_NAME, 
        dimension=1536, 
        metric="cosine", 
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    time.sleep(2) # Wait for creation

    # 2. Read and Process text file manually
    print("📖 Reading transcripts file...")
    try:
        with open(FILE_PATH, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"❌ Error: File '{FILE_PATH}' not found.")
        return

    # Separates content based on the header.
    # Regex looks for: --- VIDEO ID: XXXXX ---
    # NOTE: Ensure your transcripts.txt uses this English header format!
    parts = re.split(r'--- VIDEO ID: (.*?) ---', content)

    documents = []
    
    # Split generates a list where: item[0] is trash, item[1] is ID, item[2] is text...
    # Skip item[0] and iterate by 2
    for i in range(1, len(parts), 2):
        video_id = parts[i].strip()
        video_text = parts[i+1].strip()
        
        if video_id and video_text:
            print(f"✅ Processing ID: {video_id} (Length: {len(video_text)} chars)")
            
            # Create Document with CORRECT METADATA
            doc = Document(
                page_content=video_text,
                metadata={"source": video_id} 
            )
            documents.append(doc)

    if not documents:
        print("❌ No videos found. Check if transcripts.txt has headers '--- VIDEO ID: ... ---'")
        return

    # 3. Split into Chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"✂️ Total chunks generated: {len(chunks)}")

    # 4. Upload to Pinecone
    print("🚀 Sending to Pinecone...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print("🏁 Success! Database updated with correct IDs.")

if __name__ == "__main__":
    upload_transcripts()