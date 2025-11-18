import os
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Ensure the GOOGLE_API_KEY is set in the environment
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables or .env file.")

# Set the environment variable for LangChain components to pick up automatically
# This is usually done by load_dotenv(), but explicit confirmation doesn't hurt.
os.environ['GOOGLE_API_KEY'] = GOOGLE_API_KEY

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS # Use langchain_community for FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# --- Helper Functions ---

def get_pdf_text(pdf_docs):
    """Extracts text from a list of PDF documents."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    """Splits text into chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """Generates embeddings and creates a FAISS vector store."""
    # Use the recommended GoogleGenerativeAIEmbeddings with the correct model format
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004") 
    
    # FAISS handles the embedding process internally
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings) 
    return vector_store

def get_conversational_chain(vector_store):
    """Creates a conversational chain for Q&A."""
    # Use the recommended ChatGoogleGenerativeAI model
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm, 
        retriever=vector_store.as_retriever(), 
        memory=memory
    )
    return conversation_chain

# --- Example Usage (requires input PDFs in a list named 'pdf_docs') ---
# Example placeholder for how you would use these functions:
'''
if __name__ == "__main__":
    # Assume 'pdf_docs' is a list of file paths to your PDFs
    pdf_docs = ["doc1.pdf", "doc2.pdf"] 

    raw_text = get_pdf_text(pdf_docs)
    text_chunks = get_text_chunks(raw_text)
    vector_store = get_vector_store(text_chunks)
    conversation_chain = get_conversational_chain(vector_store)
    
    # Now you can use conversation_chain to process user questions
    # response = conversation_chain({"question": "What is the main topic?"})
    # print(response['answer'])
'''

