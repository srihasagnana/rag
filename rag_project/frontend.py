import streamlit as st
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI
import uuid
from dotenv import load_dotenv

st.header("Welcome to the RAG Project")

pdf_file = st.file_uploader("Upload your document:", type=["pdf"])
user_ques=st.text_input("enter the question:")
submit=st.button("result")

if pdf_file:
    os.makedirs("uploaded_file",exist_ok=True)
    save_file=os.path.join(
        "uploaded_file",
        pdf_file.name
    )
    with open(save_file,"wb") as f:
        f.write(pdf_file.getbuffer())
    st.success("pdf uploaded")

    pdf_loaded=PyMuPDFLoader(
        save_file
    ).load()

    text_chunks=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    chunks=text_chunks.split_documents(pdf_loaded)

    texts=[
        doc.page_content
        for doc in chunks
    ]

    model=SentenceTransformer("all-MiniLM-L6-v2")
    embeddings=model.encode(texts)

    client=chromadb.PersistentClient(path="../data/chroma_db")
    collection=client.get_or_create_collection(name="rag_pdf_collection")
    collection.add(
        ids=[str(uuid.uuid4()) for i in range(len(texts))],
        embeddings=embeddings.tolist(),
        documents=texts
    )

    if submit:
        query_text_embedding=model.encode([user_ques])
        received_docs=collection.query(query_embeddings=query_text_embedding.tolist(),n_results=3)
        context="\n".join(
            received_docs["documents"][0]
        )
        st.write(context)
        load_dotenv()
        openai_client=api_key=OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        def get_completion(prompt,model="llama-3.1-8b-instant"):
            messages=[{"role":"user","content":prompt}]
            llm_response=openai_client.chat.completions.create(
                messages=messages,
                model=model,
                temperature=0.8
            )
            return llm_response.choices[0].message.content
        
        
        prompt=f"""answer only from the context. 
        context:{context}
        question:{user_ques}"""
        
        st.write("ai generated:",get_completion(prompt))