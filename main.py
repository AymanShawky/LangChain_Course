from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

llm = ChatOpenAI(model="gpt-4o")
tools = [TavilySearch(max_results=5)]  # add the search tool to the tools list
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 jobs in langchain on linkedin")]}
    )

    # print(result)
    # Access structured response from the agent
    structured = result.get("structured_response", None)
   # print(structured if structured is not None else result)
    print("--------------------------------")
    print("Answer: ", structured.answer)
    print("Sources: ", "\n".join([source.url for source in structured.sources]))


if __name__ == "__main__":
    main()
