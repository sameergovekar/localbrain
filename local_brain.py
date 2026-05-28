import ollama

def ask_my_ai(user_question):
    # The System Prompt is the core identity of your AI.
    # We are setting it up right now to handle Hinglish and Indian context.
    system_instruction = """
    You are a highly capable, private AI assistant running locally. 
    You perfectly understand Indian cultural context, Hinglish, and mixed date formats (like DD/MM/YYYY).
    Your goal is to be highly analytical, factual, and concise. 
    You are an expert at analyzing daily life data and financial information.
    """

    print("Thinking...\n")

    # This calls the Qwen2.5 model you downloaded via Ollama
    response = ollama.chat(
        model='qwen2.5', 
        messages=[
            {'role': 'system', 'content': system_instruction},
            {'role': 'user', 'content': user_question}
        ]
    )

    return response['message']['content']

# --- Let's test the Engine ---
if __name__ == "__main__":
    print("Welcome to your Local AI Foundation.")
    
    # A test query combining Hinglish and a financial/daily life topic
    test_query = "Namaste! Agar mujhe apne daily expenses track karne hain, what are 3 simple rules I should follow in India?"
    
    print(f"You asked: {test_query}\n")
    
    answer = ask_my_ai(test_query)
    
    print("🤖 Local AI Response:")
    print("-" * 40)
    print(answer)
