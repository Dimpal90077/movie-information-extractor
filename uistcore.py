import streamlit as st
import asyncio

# Fix Windows async issue (important for Streamlit)
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="🎬 Universal AI Movie Extractor",
    page_icon="🎥",
    layout="centered"
)

# ---------------- HEADER ----------------
st.markdown(
    "<h1 style='text-align:center; color:#ff4b4b;'>🎬 Universal AI Movie Information Extractor</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>✨ Extract structured movie data from ANY paragraph using AI ✨</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- MODEL ----------------
class Movie(BaseModel):
    title: str
    release_year: int
    genre: List[str]
    director: Optional[str]
    cast: Optional[List[str]]
    rating: Optional[float]
    summary: List[str]

# ---------------- LOAD ENV ----------------
load_dotenv()

parser = PydanticOutputParser(pydantic_object=Movie)

llm = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0
)

# ---------------- PROMPT ----------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are a universal AI movie information extractor 🎬.

Task:
- Extract structured data from ANY movie-related paragraph
- Do NOT assume missing information
- If data not present → return null
- Be accurate and consistent

Return format strictly:
{format_instructions}
"""),
    ("human", "{paragraph}")
])

# ---------------- INPUT UI ----------------
para = st.text_area(
    "📝 Enter ANY Movie Paragraph",
    placeholder="Paste movie description, review, summary, or article...",
    height=160
)

# ---------------- BUTTON ----------------
if st.button("🚀 Extract Movie Information"):

    if not para.strip():
        st.warning("⚠️ Please enter a paragraph first!")
    else:
        with st.spinner("🎬 AI is analyzing your movie..."):

            final_prompt = prompt.format_messages(
                paragraph=para,
                format_instructions=parser.get_format_instructions()
            )

            response = llm.invoke(final_prompt)

            try:
                movie = parser.parse(response.content)

                st.success("✅ Extraction Completed Successfully!")

                st.divider()

                # ---------------- CARD STYLE UI ----------------
                st.subheader("🎥 Movie Details Dashboard")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 🎬 Title")
                    st.info(movie.title)

                    st.markdown("### 📅 Release Year")
                    st.success(movie.release_year)

                    st.markdown("### 🎭 Genre")
                    st.write(" | ".join(movie.genre))

                with col2:
                    st.markdown("### 🎬 Director")
                    st.warning(movie.director or "N/A")

                    st.markdown("### ⭐ Rating")
                    st.error(movie.rating or "N/A")

                st.divider()

                # ---------------- CAST ----------------
                st.subheader("🌟 Cast")
                if movie.cast:
                    for actor in movie.cast:
                        st.markdown(f"🎭 {actor}")
                else:
                    st.write("N/A")

                st.divider()

                # ---------------- SUMMARY ----------------
                st.subheader("📖 Summary Points")

                for i, point in enumerate(movie.summary, 1):
                    st.markdown(f"📌 **{i}.** {point}")

                st.divider()

                # ---------------- DOWNLOAD ----------------
                st.download_button(
                    label="📥 Download JSON Report",
                    data=movie.json(indent=2),
                    file_name="movie_data.json",
                    mime="application/json"
                )

                # ---------------- SUCCESS FOOTER ----------------
                st.markdown(
                    "<p style='text-align:center; color:gray;'>Built with ❤️ using LangChain + Mistral AI</p>",
                    unsafe_allow_html=True
                )

            except Exception as e:
                st.error("❌ Failed to parse AI response")
                st.code(str(e))