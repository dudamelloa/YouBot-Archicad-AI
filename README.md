🏗️ YouBot: Archicad AI Assistant

YouBot is a multimodal AI agent designed to assist architects and students with Archicad. It utilizes a RAG (Retrieval-Augmented Generation) architecture to answer technical questions based on curated YouTube tutorials, perform calculations, and even interact with the local software environment.

🚀 Key Features

🎥 Video RAG System: Retrieves precise answers from a vector database (Pinecone) containing indexed YouTube transcripts.

🎙️ Voice Interaction: Integrated Speech-to-Text using OpenAI Whisper, allowing users to ask questions via microphone.

🧠 Conversational Memory: The agent remembers previous context (e.g., "How do I create a wall?" -> "How do I change its height?").

🧰 Agentic Tools:

Youtube: Searches the knowledge base.

web_search: Searches the internet (DuckDuckGo) for up-to-date specs or bugs.

calculator: Performs unit conversions (meters/feet) and area calculations.

open_archicad: Actionable tool that launches the Archicad application on the host machine.

📊 Evaluation: Integrated with LangSmith for tracing, monitoring, and evaluating QA performance.

🛠️ Tech Stack

Core: Python 3.11

Interface: Streamlit

LLM Orchestration: LangChain (Agents & Tools)

Model: OpenAI GPT-4o-mini & Whisper-1

Vector Database: Pinecone (Serverless)

Data Source: YouTube Transcript API

📂 File Structure

Final Project 4/
│
├── app.py                # Main Application (Streamlit + Agent Logic)
├── get_transcripts.py    # ETL Script: Fetches transcripts from YouTube
├── embed_videos.py       # ETL Script: Chunks text & Uploads to Pinecone
├── evaluation.py         # Testing script with LangSmith evaluation
├── transcripts.txt       # Local raw data storage
├── requirements.txt      # Project dependencies
└── .env                  # API Keys (Not included in repo)


⚙️ Installation & Setup

1. Clone the repository

git clone [(https://github.com/dudamelloa/YouBot-Archicad-AI.git)]
cd "Final Project"


2. Create a Virtual Environment

# Windows
python -m venv venv
.\venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate


3. Install Dependencies

pip install -r requirements.txt


4. Configure Environment Variables

Create a .env file in the root directory and add your keys:

OPENAI_API_KEY="sk-..."
PINECONE_API_KEY="pc-..."
PINECONE_INDEX_NAME="chatbot-transcripts"

# Optional: For Evaluation
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT="[https://api.smith.langchain.com](https://api.smith.langchain.com)"
LANGCHAIN_API_KEY="lsv2-..."
LANGCHAIN_PROJECT="YouBot_Project"


🏃‍♂️ How to Run

Step 1: Ingest Data (ETL Pipeline)

If the database is empty or you added new videos to the list:

Run the get_transcripts to download captions:

python get_transcripts.py


Run the uploader to index data into Pinecone:

python embed_videos.py


Step 2: Launch the Chatbot

Start the Streamlit interface:

streamlit run app.py


Step 3: Evaluate (Optional)

To run the automated QA evaluation against the ArchiCAS Dataset:

python evaluation.py


🧪 Evaluation Methodology

The project uses LangSmith to evaluate the agent's performance.

Metric: QA Match (Correctness based on reference), Relevance, and Completeness.

Judge: GPT-4o acts as a judge to compare the bot's actual response against the reference transcript data.

👤 Author

Maria Eduarda de Mello Amaral Oliveira
AI Engineering Bootcamp - Final Project