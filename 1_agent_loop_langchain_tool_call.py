from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

LLM_MODEL = "gpt-4o" #"llama3.2" 
MAX_ITARATIONS = 4

@tool
def get_product_price(product_name: str) -> float:
    """Get the price of a product in the catalog"""
    print(f"Getting price for {product_name}")
    prices = {
        "laptop": 1950.0,
        "headphone": 200.0,
        "mouse": 30.0,
    }
    return prices.get(product_name.lower(), 0.0)

@tool
def apply_discount(product_price: float, discount: float) -> float:
    """Apply a discount to a product price"""
    print(f"Applying discount {discount} to {product_price}")
    return product_price * (1 - discount)

# provide model provider with model name
#llm = init_chat_model(model=f"ollama:{LLM_MODEL}", temperature=0.0)
llm = init_chat_model(model=LLM_MODEL, temperature=0.0)
tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}

# Agent Loop

def run_agent(question: str) -> str:
    llm_with_tools = llm.bind_tools(list(tools.values()))


    messages = [
        SystemMessage(content=(
            "You are a helpful assistant for product pricing and discounts.\n"
            f"You have access to these tools: {', '.join(tools.keys())}.\n"
            "STRICT RULES - follow exactly:\n"
            "1) Never guess product prices, ONLY use tools\n"
            "2)You must use tools first. Call get_product_price now, using the product from the user question."
            "3) You must call get_product_price first when a price is requested.\n"
            "4) Use apply_discount only after obtaining product_price.\n"
            "5) For a 10% discount, pass discount=0.10.\n"
            "6) After tool results are available, provide the final numeric answer."
            )
        
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITARATIONS + 1):
        print(f"\n ---- Iterantion {iteration} -----")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls
        
        #if no tool calls, this is the final answer
        if not tool_calls:
            print(f"\n Final answer: {ai_message.content}")
            return ai_message.content
        
        # process the first tool call -- force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f" selected tool {tool_name} with args: {tool_args}")

        tool_to_use = tools.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} is not found.")
        
        observation = tool_to_use.invoke(tool_args)
        print(f"  [total Result] : {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )
    
    print("Error: Max iteration limit reached without final answer.")
    return None


if __name__ == "__main__":
    print("Hello LangChian Agent (bind tools):")
    print(run_agent("What is the price of a laptop after apply a 10% discount?"))