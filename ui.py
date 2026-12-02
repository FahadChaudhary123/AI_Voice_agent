"""Where the agent's output goes. ConsoleUI prints to the terminal; gui.py has a
window version with the same methods."""


class ConsoleUI:
    console = True  # keyboard hints such as Ctrl+C apply
    def user(self, text: str, voice: bool) -> None:
        print(f"\nYou{' (voice)' if voice else ''}> {text}")

    def agent_start(self) -> None:
        print("Agent> ", end="", flush=True)

    def agent_piece(self, text: str) -> None:
        print(text, end="", flush=True)

    def agent_end(self) -> None:
        print()

    def say(self, text: str) -> None:
        """A complete short agent message (confirmations, 'Yes?')."""
        print(f"Agent> {text}")

    def info(self, text: str) -> None:
        print(f"  · {text}")

    def block(self, text: str) -> None:
        """Multi-line output such as /help or /facts."""
        print(text)

    def tool(self, name: str, args: dict) -> None:
        if name == "get_weather":
            print(f"(checking the weather for {args.get('city', '?')}...) ", end="", flush=True)

    def status(self, state: str) -> None:
        """idle | listening | recording | thinking | speaking. The console doesn't show it."""

    def mode_changed(self, mode: str) -> None:
        pass
