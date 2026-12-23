# streamlit_basic_chatbot.py
# 입력한 질문을 Claude에 보내고 답변을 보여주는 기본 챗봇 Streamlit 앱.

import streamlit as st
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

# .env의 ANTHROPIC_API_KEY를 환경변수로 등록 (ChatAnthropic이 이 값을 읽음)
load_dotenv()

# 메인 화면에 띄울 제목 설정
st.title("Chatbot")

# 사용자와의 상호작용 간에 데이터를 유지하기 위해 session_state를 설정해야함
# 화면 진입시, AI의 인사말 지정
if "messeages" not in st.session_state:
    st.session_state["messages"] = [{"role" : "assistant", "content" : "무엇을 도와드릴까요?"}]

# tkdydwksk AI가 질문/답변을 주고받을 시, 이를 기록하는 session_state
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# chatbot으로 활용할 AI 모델 선언
# max_tokens에는 답변 전에 생각하는 데 쓰는 토큰도 포함되므로 넉넉히 둔다
chat = ChatAnthropic(model = 'claude-haiku-5-5',max_tokens = 4096)

# chat_input()에 입력값이 있는 경우
if prompt := st.chat_input() :
    # messages라는 session_state에 역할은 사용자, 콘텐츠는 프롬프트를 각각 저장
    st.session_state.messages.append({"role":"user", "content":prompt})

    # chat_message()함수로 사용자 채팅 버블에 prmopt 메세지를 기록
    st.chat_message("user").write(prompt)

    response = chat.invoke(prompt)
    # 응답에 생각 블록이 섞여 올 수 있어 글만 꺼낸다. 모델이 거절하면 글이 비어 있으므로 안내 문구로 바꾼다
    msg = response.text() or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."

    # message라는 session_state에 역할은 AI, 콘텐츠는 API답변을 각각 저장
    st.session_state.messages.append({"role":"assistant", "content":msg})

    # chat_message()함수로 AI 채팅 버블에 API 답변을 기록
    st.chat_message("assistant").write(msg)
    