import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

llm = ChatMistralAI(model="mistral-small-latest")

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert movie information extractor. "
     "Extract useful structured information from movie descriptions. "
     "Be accurate and concise."),

    ("human",
     "Extract all useful information from the following movie description:\n\n{paragraph}")
])

# UI CONFIG
st.set_page_config(page_title="🎬 Movie Extractor", page_icon="🎥", layout="centered")

st.title("🎬✨ Movie Information Extractor")
st.write("Paste a movie description and get structured insights instantly ⚡")

# Input box
para = st.text_area("📌 Enter Movie Description")

# 🔥 Additional Feature: Word Count
if para:
    st.info(f"📝 Word Count: {len(para.split())}")

# Button
if st.button("🚀 Extract Info"):
    if para.strip():

        with st.spinner("🔍 Extracting movie details..."):
            final_prompt = prompt.format_messages(paragraph=para)
            response = llm.invoke(final_prompt)

        st.success("✅ Extraction Completed!")

        st.subheader("🎯 Extracted Information")
        st.write(response.content)

        # 🔥 Extra Feature: Quick Preview Box
        st.subheader("📖 Input Preview")
        st.write(para)

    else:
        st.warning("⚠️ Please enter a movie description first!")