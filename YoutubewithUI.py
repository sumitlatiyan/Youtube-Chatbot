# streamlit run YoutubewithUI.py --server.port 8501
import os
import streamlit as st

from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

# Load KEys stored in Constants.py file
from Constants import GEMINI_API_KEY, HUGGINGFACEHUB_API_TOKEN
#Setting environment variables
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACEHUB_API_TOKEN
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

#function to get video and transcript from youtube
def create_rag_from_youtube(video_url):
    loader = YoutubeLoader.from_youtube_url(video_url)
    documents = loader.load()
    #Spiltting into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(documents)
    #initializing Embedding model we used hugging face free model here
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    #Stored in FAISS vector
    return FAISS.from_documents(docs, embeddings)


def create_qa_chain(vectorstore):
    #retrieving related chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    #intializing LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    #using pipeline and runnable concept to call chain
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="YouTube RAG QA", layout="wide")

st.title("🎥 YouTube Video Q&A (RAG)")
st.write("Ask questions about any YouTube video!")

# Input for URL
video_url = st.text_input("Enter YouTube URL")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None


# Process button
if st.button("Process Video"):
    if not video_url:
        st.warning("Please enter a YouTube URL")
    else:
        with st.spinner("Processing video... ⏳"):
            vs = create_rag_from_youtube(video_url)
            chain = create_qa_chain(vs)

            st.session_state.vectorstore = vs
            st.session_state.qa_chain = chain

        st.success("✅ Video processed! You can now ask questions.")


# -------------------------------
# VIDEO PLAYER
# -------------------------------
if video_url:
    st.video(video_url)


# -------------------------------
# Q&A SECTION
# -------------------------------
if st.session_state.qa_chain:
    st.subheader("💬 Ask Questions")

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    query = st.text_input("Your question")

    if st.button("Ask"):
        if query:
            with st.spinner("Thinking... 🤔"):
                response = st.session_state.qa_chain.invoke(query)

            st.session_state.chat_history.append(("You", query))
            st.session_state.chat_history.append(("AI", response))

    # Display chat
    for role, msg in st.session_state.chat_history:
        if role == "You":
            st.markdown(f"**🧑 You:** {msg}")
        else:
            st.markdown(f"**🤖 AI:** {msg}")