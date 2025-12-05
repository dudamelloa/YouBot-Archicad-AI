import streamlit as st
import os
import subprocess
from dotenv import load_dotenv

# --- GENERAL IMPORTS ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage

# --- EXTRA TOOLS IMPORTS ---
from langchain_community.tools import DuckDuckGoSearchRun

# --- AUDIO IMPORTS ---
from audio_recorder_streamlit import audio_recorder
from openai import OpenAI

load_dotenv()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="YouBot - Archicad Assistant",
    page_icon="🏗️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- CSS FOR CLEAN UI ---
hide_streamlit_style = """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    section[data-testid="stSidebar"] {display: none;}
    .block-container {padding-top: 1rem;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.title("🏗️ YouBot: Archicad Expert")
st.caption("Speak or type your question. I have access to videos, the web, and the software.")

# =======================================================
# 1. AGENT CONFIGURATION
# =======================================================

@st.cache_resource
def get_agent():
    """Configures and returns the agent."""
    
    # --- A. PINECONE CONFIGURATION ---
    index_name = os.getenv("PINECONE_INDEX_NAME", "chatbot-transcripts")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # --- B. TOOLS DEFINITION ---
    
    @tool
    def search_youtube(query: str) -> str:
        """MAIN TOOL. Search in Archicad tutorials. Use to teach commands."""
        docs = retriever.invoke(query)
        if not docs:
            return "Nothing found in the videos."
        
        results = []
        for doc in docs:
            vid = doc.metadata.get("source", "Unknown")
            results.append(f"--- VIDEO ID: {vid} ---\n{doc.page_content}\n")
        return "\n".join(results)

    @tool
    def search_web(query: str) -> str:
        """Search the web for technical info not available in the videos."""
        search_func = DuckDuckGoSearchRun()
        return search_func.run(query)

    @tool
    def calculator(expression: str) -> str:
        """Convert units (m/ft) or calculate areas. Use only math."""
        try:
            allowed_names = {"pi": 3.14159, "sqrt": lambda x: x**0.5}
            code = compile(expression, "<string>", "eval")
            for name in code.co_names:
                if name not in allowed_names:
                    raise NameError(f"Use only basic mathematics.")
            return str(eval(code, {"__builtins__": {}}, allowed_names))
        except Exception as e:
            return f"Error: {e}"

    @tool
    def open_archicad() -> str:
        """Opens the Archicad software."""
        # Ensure this path is correct for your demo machine
        archicad_path = r"C:\Program Files\Graphisoft\Archicad 28\Archicad.exe"
        try:
            subprocess.Popen([archicad_path])
            return "✅ Archicad opening..."
        except Exception as e:
            return f"❌ Error: {e}"

    tools = [search_youtube, search_web, calculator, open_archicad]

    # --- C. CREATE AGENT ---
    agent = create_agent(
        model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        tools=tools,
        system_prompt=(
            "You are an Archicad Specialist. "
            "Always cite the Video ID when using tutorials. "
            "Use search_youtube FIRST before using web search."
        )
    )

    return agent

# Load agent
try:
    agent = get_agent()
except Exception as e:
    st.error(f"❌ Error loading agent: {e}")
    st.stop()

# =======================================================
# 2. CHAT & AUDIO INTERFACE
# =======================================================

if "msgs" not in st.session_state:
    st.session_state.msgs = []

# Display messages
for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.write(m["content"])

def process_input(user_input):
    """Process text or audio input."""
    if not user_input:
        return

    # 1. Show user question
    st.session_state.msgs.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # 2. Prepare history for the agent
    messages = []
    for msg in st.session_state.msgs[:-1]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    # 3. Generate response
    with st.chat_message("assistant"):
        try:
            with st.spinner("Processing..."):
                # Invoke agent with history + new input
                response = agent.invoke({
                    "messages": messages + [HumanMessage(content=user_input)]
                })
            
            # --- EXTRACT RESPONSE ---
            if isinstance(response, dict) and "messages" in response:
                response_text = response["messages"][-1].content
            else:
                response_text = str(response)
            
            st.write(response_text)
            st.session_state.msgs.append({"role": "assistant", "content": response_text})
        except Exception as e:
            st.error(f"❌ Error processing: {e}")

# --- INPUT CONTROLS ---
col1, col2 = st.columns([0.85, 0.15])

with col1:
    text_input = st.chat_input("Type your question...")

with col2:
    audio_bytes = audio_recorder(
        text="",
        recording_color="#e8b62c",
        neutral_color="#6aa36f",
        icon_size="2x"
    )

final_input = None

if text_input:
    final_input = text_input

elif audio_bytes:
    with st.spinner("🎤 Listening..."):
        with open("temp_audio.wav", "wb") as f:
            f.write(audio_bytes)
        
        try:
            client = OpenAI()
            with open("temp_audio.wav", "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1", 
                    file=audio_file
                )
            final_input = transcript.text
            st.info(f"🎤 Transcription: {final_input}")
        except Exception as e:
            st.error(f"❌ Whisper Error: {e}")
        finally:
            if os.path.exists("temp_audio.wav"):
                os.remove("temp_audio.wav")

if final_input:
    process_input(final_input)