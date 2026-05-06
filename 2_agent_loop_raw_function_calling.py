from dotenv import load_dotenv
load_dotenv()

# will use Ollame chat object
import ollama

LLM_MODEL = "llama3.2" 
MAX_ITARATIONS = 4

def get_product_price(product_name: str) -> float:
    """Return the catalog price for a product.

    Args:
        product_name: Name of the product to look up (for example, "laptop").

    Returns:
        The product price as a float. Returns 0.0 if the product is not found.
    """
    print(f"Getting price for {product_name}")
    prices = {
        "laptop": 1950.0,
        "headphone": 200.0,
        "mouse": 30.0,
    }
    return prices.get(product_name.lower(), 0.0)

def apply_discount(product_price: float, discount: float) -> float:
    """Apply a percentage discount to a product price.

    Args:
        product_price: Original product price before discount.
        discount: Discount ratio between 0 and 1 (for example, 0.10 for 10%).

    Returns:
        The final discounted price as a float.
    """
    print(f"Applying discount {discount} to {product_price}")
    return product_price * (1 - discount)


tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}


# Agent Loop

def run_agent(question: str) -> str:
    
    messages = [
        {
            "role": "system",
           "content": (
            "You are a helpful assistant for product pricing and discounts.\n"
            f"You have access to these tools: {', '.join(tools.keys())}.\n"
            "STRICT RULES - follow exactly:\n"
            "1) Never guess product prices, ONLY use tools\n"
            "2)You must use tools first. Call get_product_price now, using the product from the user question."
            "3) You must call get_product_price first when a price is requested.\n"
            "4) If the user asks for any discount, you MUST call apply_discount after getting product_price.\n"
            "5) For a 10% discount, pass discount=0.10.\n"
            "6) After tool results are available, provide the final numeric answer."
            )
        },
        {"role":"user", "content": question},
    ]

    tool_outputs = {}

    
    for iteration in range(1, MAX_ITARATIONS + 1):
        print(f"\n ---- Iterantion {iteration} -----")

        response = ollama.chat(
            model=LLM_MODEL,
            tools=list(tools.values()),
            messages=messages,
        )

        ai_message = response["message"] if isinstance(response, dict) else response.message
        tool_calls = ai_message.get("tool_calls", []) if isinstance(ai_message, dict) else (ai_message.tool_calls or [])
        
        #if no tool calls, this is the final answer
        if not tool_calls:
            final_content = ai_message.get("content", "") if isinstance(ai_message, dict) else ai_message.content
            print(f"\n Final answer: {final_content}")
            return final_content
        
        messages.append(ai_message)

        # Execute all tool calls returned in this iteration.
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_args = tool_call.function.arguments

            # Normalize Ollama tool args (it may return string placeholders).
            # or I can use JSON format of the tool as per documentation
            if tool_name == "get_product_price":
                product_name = tool_args.get("product_name", "")
                tool_args = {"product_name": str(product_name)}
            elif tool_name == "apply_discount":
                raw_price = tool_args.get("product_price")
                raw_discount = tool_args.get("discount")

                # Resolve "result of get_product_price ..." placeholders.
                if isinstance(raw_price, str) and "get_product_price" in raw_price:
                    raw_price = tool_outputs.get("get_product_price", raw_price)

                try:
                    product_price = float(raw_price)
                except (TypeError, ValueError):
                    product_price = float(tool_outputs.get("get_product_price", 0.0))

                try:
                    discount = float(raw_discount)
                except (TypeError, ValueError):
                    discount = 0.0

                # If model gives 0 for a discount question, derive from user text.
                if discount == 0.0 and "%" in question:
                    import re
                    match = re.search(r"(\d+(?:\.\d+)?)\s*%", question)
                    if match:
                        discount = float(match.group(1)) / 100.0

                tool_args = {"product_price": product_price, "discount": discount}

            print(f" selected tool {tool_name} with args: {tool_args}")

            tool_to_use = tools.get(tool_name)

            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} is not found.")

            observation = tool_to_use(**tool_args)
            tool_outputs[tool_name] = observation
            print(f"  [total Result] : {observation}")

            messages.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "content": str(observation),
                }
            )
    
    print("Error: Max iteration limit reached without final answer.")
    return None


if __name__ == "__main__":
    print("Hello Ollama Agent (bind tools):")
    print(run_agent("What is the price of a laptop after apply a 10% discount?"))