from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, KNOWN_USERS

client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

SYSTEM_PROMPT = f"""You are an agent who provides 5 line summary of any famous personalities' life and achievements."""

def process_query(query: str) -> str:
    # Send query to orchestrator agent

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0.5,      # deterministic routing
        # response_format={"type": "json_object"},
    )

    return response


def main():
    print("=" * 60)
    print("  StackGen Multi-Agent System")
    print("  Supported: GitHub & Linear queries for Alice and Bob")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    query = input("\nYou: ").strip()
    response = process_query(query)

    print(f"\nAssistant: {response.choices[0].message.content}")
    # while True:
    #     try:
    #         query = input("\nYou: ").strip()
    #     except (EOFError, KeyboardInterrupt):
    #         print("\nGoodbye!")
    #         break

    #     if not query:
    #         continue

    #     if query.lower() in {"exit", "quit"}:
    #         print("Goodbye!")
    #         break

    #     response = process_query(query)
    #     print(f"\nAssistant: {response}")

if __name__ == "__main__":
    main()