
from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch



class Source(BaseModel):
    """Schema for a source used by the agent"""

    url:str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and source"""

    answer:str = (Field(description="The agent's answer to the query"))
    sources: list[Source] = Field(default_factory=list,description="List of sources used to generate the answer.")





llm = ChatOllama(model="qwen3:4b", temperature=0)
tools = [TavilySearch(max_results=5, search_depth="basic")]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")

    result = agent.invoke({"messages":[HumanMessage(content="Search for 3 job posting for an AI eng who knows LangChain in Montreal. Return your final answer using the AgentResponse tool.")]})
    print(result)

if __name__ == "__main__":
    main()
