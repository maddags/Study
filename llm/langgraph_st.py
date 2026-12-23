# langgraph_st.py
# LangGraph로 구성한 RAG 챗봇 Streamlit 앱. 저장된 벡터 DB에서 KB 보고서를 검색해 답한다.

import streamlit as st

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic

# .env의 ANTHROPIC_API_KEY를 환경변수로 등록 (ChatAnthropic이 이 값을 읽음)
load_dotenv()

# ── Streamlit 설정 ───────────────────────────
st.set_page_config(page_title="RAG 챗봇", layout="wide")
st.header("✨✨2025년 KB REPORT Q&A 챗봇✨✨")

# ── 세션 상태 초기화 ─────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── LangGraph 구성 ───────────────────────────
# 1) LLM과 벡터스토어 준비
# max_tokens에는 답변 전에 생각하는 데 쓰는 토큰도 포함되므로 넉넉히 둔다
llm = ChatAnthropic(model="claude-haiku-5-5", max_tokens=4096)
embedding_model = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large-instruct")
vectorstore = Chroma(persist_directory="./vectorstores/kb_report", embedding_function=embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 2) 프롬프트 + 체인 정의
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "대화 기록(chat history)과 최신 사용자 질문이 주어졌습니다.\n"
               "질문을 대화 기록 없이도 이해 가능한 독립형 질문으로 다시 작성하세요.\n"
               "답변은 하지 마세요. 필요 없으면 그대로 반환하세요."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

rewrite_chain = contextualize_q_prompt | llm | StrOutputParser()

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 질문‑답변 업무를 수행하는 어시스턴트입니다.\n"
               "검색된 문맥을 활용하여 최대 세 문장으로 간결히 답하세요.\n"
               "모르면 '모르겠습니다'라고 답하세요.\n\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])
answer_chain = qa_prompt | llm | StrOutputParser()

# 3) LangGraph 노드 함수 정의
def stringify_messages(msgs: list) -> str:
    lines = []
    for m in msgs:
        role = "user" if m.type == "human" else "assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)

def rewrite_node(state: dict) -> dict:
    rewritten = rewrite_chain.invoke(state)
    return {**state, "rewritten": rewritten}

def retrieve_node(state: dict) -> dict:
    docs = retriever.invoke(state["rewritten"])
    context = "\n\n".join(doc.page_content for doc in docs)
    history_txt = stringify_messages(state["chat_history"])
    full_context = context + "\n\n### 대화 기록 ###\n" + history_txt
    return {**state, "context": full_context}

def generate_node(state: dict) -> dict:
    """검색된 문맥과 대화 기록을 바탕으로 최종 답변을 만든다."""
    # 모델이 거절하면 답변이 빈 채로 온다. 빈 답변이 대화 기록에 남으면 다음 질문이 API 오류가 나므로 안내 문구로 바꾼다
    answer = answer_chain.invoke(state) or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
    return {"answer": answer}

# 4) LangGraph 그래프 구성
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# ── 3) 그래프 구성 ───────────────────────────────────
class RAGState(TypedDict, total=False):
    input: str
    chat_history: list
    rewritten: str
    context: str
    answer: dict

builder = StateGraph(RAGState)

builder.add_node("rewrite", rewrite_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "rewrite")       # set_entry_point 대체
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)        # 종료 지점 지정

rag_graph = builder.compile()

# ── Streamlit 챗 인터페이스 ─────────────────
user_input = st.chat_input("질문을 입력하세요.")
if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))

    # graph 실행
    state = {
        "input": user_input,
        "chat_history": st.session_state.chat_history,
    }
    result = rag_graph.invoke(state)

    # 결과 추가
    st.session_state.chat_history.append(AIMessage(content=result["answer"]))

# 챗 기록 출력
for msg in st.session_state.chat_history:
    with st.chat_message("user" if msg.type == "human" else "assistant"):
        st.markdown(msg.content)
