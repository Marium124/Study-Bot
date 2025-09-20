# --- Fix for ChromaDB compatibility on Streamlit Cloud ---
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
# ---------------------------------------------------------

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load environment variables from .env file
load_dotenv()

# --- Main App Logic ---
def main():
    """Main function to run the StudyBot Streamlit app."""
    
    # --- Page Configuration ---
    st.set_page_config(page_title="🤖 StudyBot Assistant", layout="wide")
    st.title("🤖 StudyBot: Your Personal Document Assistant")

    # --- Sidebar ---
    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input("Enter your Groq API Key", type="password", key="api_key_input")
        
        st.info("Welcome to StudyBot! Upload your PDF documents and start asking questions.")
        st.markdown("---")
        st.subheader("How it works:")
        st.markdown("""
        1.  Enter your Groq API key.
        2.  Upload one or more PDF files.
        3.  The bot processes the documents.
        4.  Ask any question about the content!
        """)

    # --- File Uploader ---
    uploaded_files = st.file_uploader(
        "📚 Upload your research papers or study materials (PDFs)",
        type="pdf",
        accept_multiple_files=True
    )

    # --- Conditional Logic for Processing and Chat ---
    # The app will wait here until both an API key and files are provided.
    if not api_key:
        st.warning("Please enter your Groq API Key in the sidebar to start the conversation.")
        return # Stop execution until API key is provided

    if not uploaded_files:
        st.info("Please upload your PDF documents to begin chatting.")
        return # Stop execution until files are uploaded

    # If we have both key and files, proceed with the main logic.
    try:
        llm = ChatGroq(groq_api_key=api_key, model_name="gemma2-9b-it")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    except Exception as e:
        st.error(f"Failed to initialize models. Please check your API key and connection. Error: {e}")
        return

    # Process uploaded files with a spinner
    with st.spinner("Processing documents... This may take a moment."):
        all_docs = []
        for pdf in uploaded_files:
            tmp_path = ""
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(pdf.getvalue())
                    tmp_path = tmp.name
                
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                for d in docs:
                    d.metadata["source_file"] = pdf.name
                all_docs.extend(docs)
            except Exception as e:
                st.error(f"Error processing file {pdf.name}: {e}")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

    if not all_docs:
        st.warning("Could not process any of the uploaded PDF files. Please try again with valid PDFs.")
        return

    st.success(f"✅ Successfully processed {len(all_docs)} pages from {len(uploaded_files)} PDF(s).")

    # Split documents and create vectorstore
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(all_docs)

    @st.cache_resource
    def create_vectorstore(_splits):
        return Chroma.from_documents(_splits, embeddings, persist_directory="./chroma_db_index")

    vectorstore = create_vectorstore(splits)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # --- RAG Chain Setup ---
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given a chat history and the latest user question which might reference context in the chat history, formulate a standalone question which can be understood without the chat history. Do NOT answer the question, just reformulate it if needed and otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an intelligent assistant for question-answering tasks. Use the following retrieved context to answer the question. If you don't know the answer, just say that you don't know. Be concise and helpful.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    # --- Session State and History Management ---
    if "chat_history_store" not in st.session_state:
        st.session_state.chat_history_store = {}

    def get_chat_history(session_id: str):
        if session_id not in st.session_state.chat_history_store:
            st.session_state.chat_history_store[session_id] = ChatMessageHistory()
        return st.session_state.chat_history_store[session_id]

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain, get_chat_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    # --- Chat Interface ---
    session_id = "main_chat_session"
    history = get_chat_history(session_id)

    # Display existing messages
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        st.chat_message(role).write(msg.content)

    # Handle new user input
    user_question = st.chat_input("Ask a question about the content of your documents...")
    if user_question:
        st.chat_message("user").write(user_question)
        with st.spinner("Thinking..."):
            response = conversational_rag_chain.invoke(
                {"input": user_question},
                config={"configurable": {"session_id": session_id}}
            )
            st.chat_message("assistant").write(response["answer"])

            with st.expander("🔍 Show Retrieved Context"):
                if "context" in response and response["context"]:
                    for doc in response["context"]:
                        st.info(f"Source: {doc.metadata.get('source_file', 'N/A')} | Page: {doc.metadata.get('page', 'N/A')}")
                        st.markdown(f"> {doc.page_content[:350]}...")
                else:
                    st.write("No context was retrieved for this question.")

# Entry point for the script
if __name__ == "__main__":
    main()


