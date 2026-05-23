"""Simple interactive chat with any Ollama model."""
import sys
import argparse
from ollama_client import OllamaClient, ChatMessage


def pick_model(client: OllamaClient, model_name: str = None) -> str:
    """Prompt user to select a model if not specified."""
    models = client.list_models()
    if not models:
        print("No models installed. Run: ollama pull llama3.2")
        sys.exit(1)

    if model_name:
        names = [m["name"] for m in models]
        if model_name not in names:
            print(f"Model '{model_name}' not found. Available: {names}")
            sys.exit(1)
        return model_name

    if len(models) == 1:
        return models[0]["name"]

    print("Available models:")
    for i, m in enumerate(models, 1):
        size_gb = m.get("size", 0) / 1e9
        print(f"  {i}. {m['name']} ({size_gb:.1f} GB)")

    while True:
        try:
            choice = input(f"\nSelect model [1-{len(models)}]: ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                return models[idx]["name"]
        except (ValueError, KeyboardInterrupt):
            pass
        print("Invalid choice, try again.")


def print_help() -> None:
    print("\nCommands:")
    print("  /clear    — Clear conversation history")
    print("  /system   — Set system prompt")
    print("  /history  — Show conversation history")
    print("  /model    — Switch model")
    print("  /exit     — Quit")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Ollama chat")
    parser.add_argument("--model", "-m", help="Model to use (skips selection prompt)")
    parser.add_argument(
        "--system",
        "-s",
        default="You are a helpful assistant.",
        help="System prompt",
    )
    parser.add_argument("--no-stream", action="store_true", help="Disable streaming")
    args = parser.parse_args()

    client = OllamaClient()
    if not client.is_running():
        print("Ollama not running. Start with: ollama serve")
        sys.exit(1)

    model = pick_model(client, args.model)
    system_prompt = args.system
    stream = not args.no_stream

    print(f"\nChat with {model}")
    print(f"System: {system_prompt}")
    print("Type /help for commands, Ctrl+C to quit\n")

    history = [ChatMessage("system", system_prompt)]

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue

        # Handle slash commands
        if user_input.startswith("/"):
            cmd = user_input.lower().split()[0]

            if cmd == "/exit":
                print("Bye!")
                break
            elif cmd == "/clear":
                history = [ChatMessage("system", system_prompt)]
                print("Conversation cleared.\n")
                continue
            elif cmd == "/history":
                for msg in history:
                    print(f"  [{msg.role}]: {msg.content[:80]}...")
                print()
                continue
            elif cmd == "/help":
                print_help()
                continue
            elif cmd == "/system":
                new_system = user_input[len("/system"):].strip()
                if new_system:
                    system_prompt = new_system
                    history[0] = ChatMessage("system", system_prompt)
                    print(f"System prompt updated.\n")
                else:
                    print(f"Current system: {system_prompt}\n")
                continue
            elif cmd == "/model":
                model = pick_model(client)
                print(f"Switched to {model}\n")
                continue
            else:
                print(f"Unknown command: {cmd}. Type /help\n")
                continue

        history.append(ChatMessage("user", user_input))

        print(f"\n{model}: ", end="", flush=True)
        response = ""
        try:
            if stream:
                for token in client.chat(model, history, stream=True):
                    print(token, end="", flush=True)
                    response += token
            else:
                response = client.chat(model, history, stream=False)
                print(response, end="")
        except Exception as e:
            print(f"\nError: {e}")
            history.pop()  # Remove failed user message
            continue

        print("\n")
        history.append(ChatMessage("assistant", response))


if __name__ == "__main__":
    main()
