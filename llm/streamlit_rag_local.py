# streamlit_rag_local.py
# KB 보고서 PDF를 벡터 DB에 저장하고 검색해 답하는 RAG 챗봇 Streamlit 앱 (이전 대화는 참고하지 않음).

import os
import uuid
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# .env의 ANTHROPIC_API_KEY를 환경변수로 등록 (ChatAnthropic이 이 값을 읽음)
load_dotenv()

file_path = "data/kb_2025_report.pdf"
persist_dir_path = './vectorstores/kb_report'
collection_nm = 'multilingual_e5_large_instruct'


# PDF Loader & Split Documents
@st.cache_resource
def load_and_split_pdf(file_path):
    # PDF Load
    loader = PyPDFLoader(file_path)
    
    # PDF 문서 로드(원하는 페이지까지 선택)
    documents = loader.load_and_split()[0:31]

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n", ".", " ", ""],  
        chunk_size=500,                           
        chunk_overlap=50,                         
        length_function=len
    )

    split_documents = text_splitter.split_documents(documents)

    for doc in split_documents:
        doc.page_content = "passage: " + doc.page_content.strip()

    return split_documents

def create_vectore_store(persist_dir,split_docs,collection_nm):
    # 임베딩 모델 설정
    embedding_model = HuggingFaceEmbeddings(
        model_name= 'intfloat/multilingual-e5-large-instruct',
        model_kwargs = {'device': 'cpu'},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # vectorstore 저장
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_name = collection_nm
    )

    return vectorstore

def get_vectorstore(persist_dir_path,split_docs,collection_nm):
    if os.path.exists(persist_dir_path):
        vectorsotre = Chroma(
            embedding_function=HuggingFaceEmbeddings(
                model_name= 'intfloat/multilingual-e5-large-instruct',
                model_kwargs = {'device': 'cpu'},
                encode_kwargs={"normalize_embeddings": True}
            ),
            persist_directory=persist_dir_path,
            collection_name = collection_nm
        )
        return vectorsotre
    else :
        return create_vectore_store(persist_dir_path,split_docs,collection_nm)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@st.cache_resource
def chaining(file_path,persist_dir_path,collection_nm):
    """벡터 DB 검색과 LLM을 이어 질문에 답하는 RAG 체인을 만든다."""
    split_docs = load_and_split_pdf(file_path)
    vectorstore = get_vectorstore(persist_dir_path,split_docs,collection_nm)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    llm = ChatAnthropic(
        model = 'claude-haiku-5-5',
        max_tokens = 4096 # 답변 전에 생각하는 데 쓰는 토큰도 포함되므로 넉넉히 둔다
    )

    qa_system_prompt = """
        "당신은 질문‑답변 업무를 수행하는 어시스턴트입니다.\n"
        "검색된 문맥을 활용하여 최대 세 문장으로 간결히 답하세요.\n"
        "모르면 '모르겠습니다'라고 답하세요.\n\n{context}"
    """

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),           # system에 지침 설명
            ("human", "{input}")                                # 사용자의 최신 질문이 들어옴
        ]
    )
    
    rag_chain = (
        {"context": retriever | format_docs,"input" : RunnablePassthrough()}
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def main() :
    """질문을 입력받아 RAG 체인의 답변을 보여주는 채팅 화면을 그린다."""
    st.header("✨✨2025년 KB REPORT Q&A 챗봇✨✨")
    rag_chain = chaining(file_path,persist_dir_path,collection_nm)
    
    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role" : "assistant", "content" : "2025년 KB 보고서에 대해 질문을 주세요."}]

    # 사용자가 AI가 질문/답변을 주고받을 시, 이를 기록하는 session_state
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])
    
    if prompt_message := st.chat_input("질문을 입력해주세요.") :
        st.chat_message("human").write(prompt_message)
        
        # messages라는 session_state에 역할은 사용자, 콘텐츠는 프롬프트를 각각 저장
        st.session_state.messages.append({"role":"user", "content":prompt_message})

        with st.chat_message("ai"):
            with st.spinner("생각 중...") :
                # 모델이 거절하면 답변이 빈 채로 오므로 안내 문구로 바꾼다
                response = rag_chain.invoke(prompt_message) or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
                st.session_state.messages.append({"role":"assistant", "content":response})
                st.write(response)

if __name__ == "__main__":
    main()