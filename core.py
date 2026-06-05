# from dotenv import load_dotenv
# import os
# from langchain_mistralai import ChatMistralAI

# load_dotenv()

# api_key = os.getenv("MISTRAL_API_KEY")

# print("API Key loaded:", api_key is not None)

# llm = ChatMistralAI(
#     model="mistral-small-latest",
#     api_key=api_key
# )

# response = llm.invoke("write a paragraph on world")
# print(response.content)
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

llm = ChatMistralAI(model="mistral-small-latest")

# Step 1: Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert movie information extractor. "
     "Your task is to extract useful structured information from movie descriptions "
     "and provide a clear, well-organized response. "
     "Be accurate, concise, and do not add extra information beyond the text."),

    ("human",
     "Extract all useful information from the following movie description:\n\n{paragraph}")
])

# Step 2: Take input
para = input("Give your paragraph: ")

# Step 3: Format prompt correctly
final_prompt = prompt.format_messages(paragraph=para)

# Step 4: Call LLM
response = llm.invoke(final_prompt)

print(response.content)