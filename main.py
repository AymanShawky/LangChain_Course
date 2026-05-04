from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

from schemas import AgentResponse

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
    print(structured if structured is not None else result)


if __name__ == "__main__":
    main()
