# streamlit_rag_memory.py
# KB 보고서 PDF를 벡터 DB에 저장하고 검색해 답하는 RAG 챗봇 Streamlit 앱 (이전 대화를 참고해 답함).

import streamlit as st
import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories.streamlit import StreamlitChatMessageHistory

# Q1. 장위자이레디언트의 공사비 변동에 대해 설명해 줘
# Q2. 강서센트럴아이파크는?
# Q3. 첫 번째로 질문한 게 뭐야?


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
    client = chromadb.PersistentClient(path=persist_dir_path)
    
    if collection_nm in client.list_collections() :
        vectorstore = Chroma(
            embedding_function=HuggingFaceEmbeddings(
                model_name= 'intfloat/multilingual-e5-large-instruct',
                model_kwargs = {'device': 'cpu'},
                encode_kwargs={"normalize_embeddings": True}
            ),
            persist_directory=persist_dir_path,
            collection_name = collection_nm
        )
        return vectorstore
    else :
        return create_vectore_store(persist_dir_path,split_docs,collection_nm)

@st.cache_resource
def chaining(file_path,persist_dir_path,collection_nm):
    """대화 기록을 반영해 질문을 다시 쓰고, 벡터 DB를 검색해 답하는 RAG 체인을 만든다."""
    split_docs = load_and_split_pdf(file_path)
    vectorstore = get_vectorstore(persist_dir_path,split_docs,collection_nm)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 대화를 독립적인 질문으로 변환하는 프롬프트
    contextualize_q_system_prompt = """
    대화 기록(chat history)과 최신 사용자 질문이 주어졌습니다.
    사용자 질문이 이전 대화를 참조하고 있을 수 있으므로,
    대화 기록 없이도 이해할 수 있는 **독립형 질문**으로 다시 작성하세요.
    
    ※ 주의  
    1. 질문에 **답변하지 마세요**.  
    2. 재작성할 필요가 없다면 원문 질문을 그대로 반환하세요.  
    """
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),           # system : LLM이 어떻게 행동해야 하는지 설정하는 지침 역할
            MessagesPlaceholder("chat_history"),                 # 메모리에서 "chat_histroy"의 과거 대화 메세지를 가져옴
            ("human", "{input}"),                                # 사용자의 최신 질문이 들어옴
        ]
    )

    # 검색 결과로 답변하는 프롬프트
    qa_system_prompt = """
        "당신은 질문‑답변 업무를 수행하는 어시스턴트입니다.\n"
        "검색된 문맥을 활용하여 최대 세 문장으로 간결히 답하세요.\n"
        "모르면 '모르겠습니다'라고 답하세요.\n\n{context}
    """
    
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),           # system에 지침 설명
            MessagesPlaceholder(variable_name = 'chat_history'),
            ("human", "{input}")                    # 사용자의 최신 질문이 들어옴
        ]
    )

    # LLM 설정
    llm = ChatAnthropic(
        model = "claude-haiku-5-5",
        max_tokens = 4096 # 답변 전에 생각하는 데 쓰는 토큰도 포함되므로 넉넉히 둔다
    )

    history_aware_retriever = create_history_aware_retriever(llm,retriever,contextualize_q_prompt)
    # 모델이 거절하면 답변이 빈 채로 온다. 빈 답변이 대화 기록에 남으면 다음 질문이 API 오류가 나므로 안내 문구로 바꾼다
    question_aware_chain = create_stuff_documents_chain(llm,qa_prompt) | (
        lambda answer : answer or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
    )
    rag_chain = create_retrieval_chain(history_aware_retriever,question_aware_chain)

    return rag_chain
    
def main():
    st.set_page_config(page_title="RAG 챗봇")
    st.header("✨✨2025년 KB REPORT Q&A 챗봇✨✨")

    # ───────────────── 인사말 ─────────────────
    if "greeted" not in st.session_state:
        st.chat_message("assistant").write("2025년 KB 보고서에 대해 질문을 주세요.")
        st.session_state["greeted"] = True          # 다시 실행될 때 중복 방지

    # ───────────────── 대화 히스토리 ─────────────────
    # 채팅 히스토리 객체 생성
    chat_history = StreamlitChatMessageHistory(key = "chat_messages")
    
    # 히스토리에 담긴 메세지를 전부 화면에 출력
    for msg in chat_history.messages:
        st.chat_message(msg.type).write(msg.content)

    # ───────────────── RAG 체인 준비 ─────────────────
    rag_chain = chaining(file_path,persist_dir_path,collection_nm)
    
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        lambda session_id : chat_history,
        input_messages_key = "input",
        history_messages_key = "chat_history",
        output_messages_key = "answer"
    )

    # ───────────────── 사용자 입력 처리 ─────────────────
    if prompt_message := st.chat_input("질문을 입력해주세요."):
        st.chat_message("human").write(prompt_message)
        with st.chat_message("ai"):
            with st.spinner("생각 중..."):
                config={"configurable": {"session_id": "any"}}
                response = conversational_rag_chain.invoke({"input":prompt_message},config)

                answer = response['answer']
                st.write(answer)
                with st.expander('참고 문서 확인'):
                    for doc in response['context']:
                        st.markdown(doc.metadata['source'], help = doc.page_content)

if __name__ == "__main__":
    main()