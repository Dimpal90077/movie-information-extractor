from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from  typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser
class Movie(BaseModel):
    title:str
    release_year:int
    genre:List[str]
    director:Optional[str]
    cast:Optional[List[str]]
    rating:Optional[float]
    summary:List[str]

load_dotenv()
parser=PydanticOutputParser(pydantic_object=Movie)

llm = ChatMistralAI(model="mistral-small-latest")

# Step 1: Create prompt
prompt = ChatPromptTemplate.from_messages([
    ('system',""" Extract useful structured information from movie descriptions.{format_instructions}"""),
    ('human',""" {paragraph}""")
    # ("system",
    #  "You are an expert movie information extractor. "
    #  "Your task is to extract useful structured information from movie descriptions "
    #  "and provide a clear, well-organized response. "
    #  "Be accurate, concise, and do not add extra information beyond the text."),

    # ("human",
    #  "Extract all useful information from the following movie description:\n\n{paragraph}")
])

# Step 2: Take input
para = input("Give your paragraph: ")

# Step 3: Format prompt correctly
final_prompt = prompt.format_messages(paragraph=para,
format_instructions=parser.get_format_instructions())

# Step 4: Call LLM
response = llm.invoke(final_prompt)

print(response.content)