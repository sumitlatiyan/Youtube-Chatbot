YOUTUBE VIDEO QA USING LANGCHAIN
===============================

A Retrieval-Augmented Generation (RAG) application that allows users to
ask natural-language questions about any YouTube video.

The system extracts the video transcript, converts it into embeddings,
stores them in a vector database, and retrieves relevant context to
generate accurate, grounded answers using an LLM.


WHAT THIS APPLICATION DOES
--------------------------
- Accepts a YouTube video URL
- Automatically extracts the video transcript
- Converts transcript into vector embeddings
- Stores vectors in a FAISS index
- Retrieves relevant transcript chunks for each question
- Generates answers strictly from video content
- Prevents hallucinations by enforcing context-only answers


STEPS TO USE
------------
1. Open the hosted web application
   OR run locally using:
      streamlit run filename.py

2. Paste the FULL YouTube video URL
   (not just the video ID)

3. Click the "Process Video" button

4. The video will load on the page

5. Enter your question about the video in the input box

6. Click "Ask" to get an AI-generated answer


HIGH-LEVEL FLOW (RAG PIPELINE)
------------------------------
1. Extract the YouTube video transcript using LangChain's YoutubeLoader

2. Split the transcript into overlapping text chunks

3. Convert chunks into vector embeddings using a HuggingFace model

4. Store embeddings in a FAISS vector database

5. Retrieve the most relevant transcript chunks for a question

6. Send retrieved context + question to the LLM

7. Display the generated answer to the user


ARCHITECTURE OVERVIEW
---------------------
YouTube URL
   |
   v
Transcript Loader
   |
   v
Text Splitter
   |
   v
Embedding Model
   |
   v
FAISS Vector Store
   |
   v
Retriever
   |
   v
LLM (Gemini)
   |
   v
Final Answer


TECH STACK
----------
- Language: Python
- UI Framework: Streamlit
- RAG Framework: LangChain
- LLM: Google Gemini (gemini-3-flash-preview)
- Embeddings:
  HuggingFace sentence-transformers/all-MiniLM-L6-v2
- Vector Store: FAISS
- Transcript Source: YouTube captions


PROMPTING STRATEGY
------------------
- The LLM is instructed to answer ONLY from retrieved context
- If an answer is not present in the transcript, the model responds:
  "I don't know"
- Temperature is set to 0 for deterministic, factual responses


SESSION MANAGEMENT
------------------
- Vector store and QA chain are stored in Streamlit session state
- Video is processed once per session
- Multiple questions can be asked without reprocessing
- Chat history is preserved during the session


PREREQUISITES
-------------
- Python 3.9+
- Streamlit installed
- Gemini API key
- HuggingFace API token
- YouTube video must have captions enabled


ENVIRONMENT SETUP
-----------------
Create a file named Constants.py:

GEMINI_API_KEY = "your_gemini_api_key"
HUGGINGFACEHUB_API_TOKEN = "your_huggingface_token"

These are loaded as environment variables at runtime.


INSTALLATION
------------
pip install streamlit langchain langchain-google-genai langchain-huggingface faiss-cpu


HOW TO RUN
----------
streamlit run filename.py


LIMITATIONS
-----------
- Videos without transcripts are not supported
- Very long videos may take longer to process
- Vector store is stored only in memory
- State is lost if the app restarts


FUTURE IMPROVEMENTS
-------------------
- Persist FAISS index to disk
- Timestamp-based answers
- Multi-video knowledge base
- Streaming responses
- Chat memory across sessions


WHY THIS PROJECT MATTERS
------------------------
- Demonstrates a complete RAG implementation
- Shows clean LangChain pipeline design
- Prevents LLM hallucinations with strict context control
- Strong portfolio and interview-ready example


AUTHOR
------
Built by Sumit Latiyan