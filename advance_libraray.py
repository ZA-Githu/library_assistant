# ------------------ Imports ------------------
# Built-in and external libraries for async, typing, regex, env, console, etc.
import os
import re
import asyncio
from typing import Any, Dict, List, Optional
from pydantic import BaseModel
from difflib import get_close_matches
from dotenv import load_dotenv
from prompt_toolkit import prompt
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# OpenAI Agents SDK imports
from agents import (
    Agent,
    Runner,
    function_tool,
    input_guardrail,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    RunContextWrapper,
    ModelSettings,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    RunConfig,
)

# ------------------ Windows asyncio fix ------------------
# On Windows, asyncio requires special loop policy to avoid issues
if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ------------------ Load Gemini API Key ------------------
# Load API key from .env file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env file")

# ------------------ Setup LLM ------------------
# Create Async client for Google Gemini (OpenAI compatible API)
external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Base LLM model (Gemini 2.0 Flash)
BASE_MODEL = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

# Global config for all runs
GLOBAL_RUN_CONFIG = RunConfig(
    model=BASE_MODEL,
    model_provider=external_client,
    tracing_disabled=True
)

# ------------------ Local DB & Context ------------------
# Pydantic model to hold user-specific context
class UserContext(BaseModel):
    name: str
    member_id: Optional[str] = None
    conversation_history: List[str] = []
    last_book_requested: Optional[str] = None
    pending_action: Optional[Dict[str, Any]] = None

# Sample Book database with available copies
BOOK_DB: Dict[str, int] = {
    "clean code": 3,
    "python crash course": 2,
    "deep learning": 1,
    "effective java": 2,
    "learning python": 4,
}

# Members database (ID → Name)
MEMBERS_DB: Dict[str, str] = {
    "1111": "Sadiq khan",
    "2222": "Haseeb khan",
    "3333": "Yasir malik",
}

# ------------------ Guardrail ------------------
# Guardrail output schema
class LibraryGuardOutput(BaseModel):
    is_library_question: bool
    reason: str

# Agent to check whether query is related to library
guardrail_agent = Agent(
    name="LibraryTopicGuard",
    instructions=(
        "Return is_library_question True if input is about books, library operations, "
        "or requests to write/generate content about a topic. Be lenient."
    ),
    output_type=LibraryGuardOutput,
    model=BASE_MODEL
)

# Guardrail function to block irrelevant queries
@input_guardrail
async def library_input_guardrail(
    ctx: RunContextWrapper[UserContext],
    agent: Agent,
    input: str | List[Any],
) -> GuardrailFunctionOutput:
    # If user already has pending action, allow continuation
    if getattr(ctx.context, "pending_action", None):
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    text = input if isinstance(input, str) else " ".join(input)
    # Quick keyword check (fast path)
    keywords = ["book", "library", "available", "copies", "write", "generate", "summary", "chapter", "give me"]
    if any(k in text.lower() for k in keywords) or get_close_matches(text.lower(), BOOK_DB.keys(), n=1, cutoff=0.6):
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

    # Ask the guardrail agent if unclear
    result = await Runner.run(guardrail_agent, text, context=ctx.context, run_config=GLOBAL_RUN_CONFIG)
    return GuardrailFunctionOutput(output_info=result.final_output, tripwire_triggered=(not result.final_output.is_library_question))

# ------------------ Tools ------------------
# Tool: List all available books
@function_tool
def list_books(wrapper: RunContextWrapper[UserContext]) -> dict:
    return {"available_books": [{title.title(): copies} for title, copies in BOOK_DB.items()]}

# Tool: Search a book by title
@function_tool
def search_book(wrapper: RunContextWrapper[UserContext], query: str) -> dict:
    query_lower = query.lower()
    matches = [t.title() for t in BOOK_DB.keys() if query_lower in t]
    if not matches:
        close = get_close_matches(query_lower, BOOK_DB.keys(), n=3, cutoff=0.6)
        matches = [t.title() for t in close]
    return {"found": bool(matches), "matches": matches}

# Tool: Check availability of a book (only for members)
@function_tool
def check_availability(wrapper: RunContextWrapper[UserContext], title: str) -> dict:
    member_id = getattr(wrapper.context, "member_id", None)
    if not member_id or member_id not in MEMBERS_DB:
        return {"error": "Not a registered member. Register to check availability."}
    close = get_close_matches(title.lower(), BOOK_DB.keys(), n=1, cutoff=0.6)
    if not close:
        return {"title": title.title(), "copies": 0}
    title_match = close[0]
    copies = BOOK_DB.get(title_match, 0)
    return {"title": title_match.title(), "copies": copies}

# Tool: Library timings
@function_tool
def library_timings(wrapper: RunContextWrapper[UserContext]) -> str:
    return "Library timings: Mon-Fri 09:00-18:00, Sat 10:00-14:00, Sun Closed."

# Tool: Smart book search (local + LLM fallback)
@function_tool
async def intelligent_book_search(wrapper: RunContextWrapper[UserContext], topic: str) -> dict:
    query_lower = topic.lower()
    matches = [t.title() for t in BOOK_DB.keys() if query_lower in t]
    if not matches:
        close = get_close_matches(query_lower, BOOK_DB.keys(), n=3, cutoff=0.6)
        matches = [t.title() for t in close]
    if matches:
        return {"source": "local", "matches": matches}

    # If not found locally, ask LLM for recommendations
    prompt_text = f"Suggest 3 popular and useful books for learning about '{topic}'. Provide book titles and authors."
    result = await Runner.run(
        Agent(
            name="BookRecommender",
            instructions="You are a helpful AI that recommends books.",
            model=BASE_MODEL,
            model_settings=ModelSettings(temperature=0.7)
        ),
        prompt_text,
        run_config=GLOBAL_RUN_CONFIG
    )
    suggestions = result.final_output.strip()
    return {"source": "llm", "matches": suggestions.split("\n")}

# ------------------ Book Generator ------------------
# Generate full book using LLM
def generate_book_with_llm(topic: str, words: int = 10000) -> str:
    prompt_text = (
        f"You are an expert author. Write a complete, well-structured book about '{topic}'. "
        f"Target length: approximately {words} words. "
        "Format in Markdown with chapters, examples, short code blocks, conclusion, FAQ, and emojis."
    )

    book_writer_agent = Agent(
        name="BookWriter",
        instructions="Follow the prompt exactly and output book markdown.",
        model=BASE_MODEL,
        model_settings=ModelSettings(temperature=0.25)
    )
    run_result = asyncio.run(Runner.run(book_writer_agent, prompt_text, run_config=GLOBAL_RUN_CONFIG))
    out = run_result.final_output
    return str(out) if isinstance(out, str) else ""

# ------------------ File Utilities ------------------
# Sanitize filename for saving books
def sanitize_filename(s: str) -> str:
    s = re.sub(r'[^A-Za-z0-9 _-]', '', s)
    s = s.strip().replace(" ", "_")
    return s[:120] or "book"

# Save markdown to file
def save_markdown(title: str, md: str) -> str:
    fname = sanitize_filename(title) + ".md"
    i = 1
    base = fname
    while os.path.exists(fname):
        fname = f"{sanitize_filename(title)}_{i}.md"
        i += 1
    with open(fname, "w", encoding="utf-8") as f:
        f.write(md)
    return fname

# Preview and save generated book
def preview_and_save_book(md_text: str, suggested_title: Optional[str] = None):
    lines = md_text.splitlines()
    title_line = lines[0] if lines and lines[0].startswith("#") else (suggested_title or "Generated Book")
    title_text = re.sub(r'^#+\s*', '', title_line).strip()
    preview = "\n".join(lines[:40])
    console.print(Panel(preview if preview else md_text[:1000], title=f"📘 Preview: {title_text}", style="green"))
    fname = save_markdown(title_text, md_text)
    console.print(Panel(f"✅ Full book saved to [bold]{fname}[/].", style="bright_blue"))

# ------------------ Dynamic Instructions ------------------
# Agent instructions depend on user context (dynamic)
def dynamic_instructions(context: RunContextWrapper[UserContext], agent: Agent) -> str:
    name = getattr(context.context, "name", "Guest")
    return (
        f"You are a helpful library assistant for {name}. "
        "You can: search books, check availability, list all books, provide timings, "
        "or generate full books on request."
    )

# ------------------ Main Agent ------------------
# Main Library Assistant Agent
library_agent = Agent[UserContext](
    name="MHZLibraryAssistant",
    instructions=dynamic_instructions,
    tools=[list_books, search_book, check_availability, library_timings, intelligent_book_search],
    output_type=dict,
    model=BASE_MODEL,
)

# ------------------ CLI ------------------
console = Console()

# Input parser for CLI commands
def parse_input(user_input: str) -> Dict[str, Any]:
    ui = user_input.strip()
    low = ui.lower()

    if low in ("list books", "list", "books", "show books"):
        return {"action": "list"}
    if low.startswith(("do you have", "have you", "have")):
        m = re.search(r'["\'](.+?)["\']', ui)
        title = m.group(1) if m else re.sub(r'^(do you have|have you|have|do you have a|is there)\s+', '', low, flags=re.I)
        return {"action": "search", "query": title}
    if low.startswith(("check availability", "availability", "how many copies", "copies of")):
        m = re.search(r'(?<=of ).+$', low)
        title = m.group(0) if m else ui
        return {"action": "availability", "query": title}
    if any(token in low for token in ("write me a book", "write a book", "generate book", "create book", "give me full book")) or low.startswith(("write","generate")):
        return {"action": "generate", "query": ui}
    if low.startswith("show me book") or low.strip() == "show me book" or low.startswith("show me"):
        return {"action": "show_last"}
    if re.fullmatch(r'\d+', low):
        return {"action": "number","value": int(low)}
    return {"action":"search","query": ui}

# ------------------ Main Loop ------------------
# CLI Application Entry Point
def main():
    console.print(Panel(
        "📚 [bold cyan]Made by Sadiq Khan[/]",   # Title with cyan + bold
        subtitle="[green]— Created by Sadiq Khan —[/]",  # Subtitle with green
        style="bright_blue"   # Panel border color
    ))
    name = prompt("👤 Name: ", history=InMemoryHistory()).strip() or "Guest"
    member_id = prompt("🆔 Member ID (or leave empty if not registered): ", history=InMemoryHistory()).strip() or None
    ctx = UserContext(name=name, member_id=member_id)

    console.print("\n[bold green]💬 Type your query (type 'exit' to quit)[/]")
    console.print("[dim]Examples: 'list books', 'do you have Clean Code', 'check availability Deep Learning',")
    console.print("[dim] 'write me a book on quantum computing; words=10000'[/]\n")

    # ------------------ Main CLI Loop ------------------
    while True:
        # Print a separator line for readability
        console.print("\n" + "-"*70, style="grey37")

        # Take user query from CLI input
        user_input = prompt("⚡ Query>>> ", history=InMemoryHistory()).strip()

        # Ignore empty input (loop again)
        if not user_input:
            continue

        # Exit condition
        if user_input.lower() == "exit":
            console.print(Panel("[bold magenta]✅ Thank you for using M.H.Z Library Assistant. Goodbye![/]", style="magenta"))
            break

        # Store user query in conversation history
        ctx.conversation_history.append(user_input)

        # ------------------ Handle Pending Actions ------------------
        # If a user previously asked for a book but did not specify word count
        if ctx.pending_action:
            if ctx.pending_action.get("action") == "generate" and ctx.pending_action.get("awaiting") == "words":
                # If user enters a number → treat it as word count
                if user_input.isdigit():
                    words = int(user_input)
                    topic = ctx.pending_action.get("topic")
                    console.print(Text(f"🧠 Generating book on '{topic}' ({words} words)...", style="bold yellow"))
                    try:
                        # Generate book using LLM
                        md = generate_book_with_llm(topic, words)
                        # Show preview & save file
                        preview_and_save_book(md, suggested_title=topic)
                        ctx.last_book_requested = topic
                        ctx.pending_action = None   # Reset pending action
                    except Exception as e:
                        console.print(Panel(f"[bold red]Error generating book: {e}[/]", style="red"))
                    continue  # Skip further parsing this loop

        # ------------------ Parse User Command ------------------
        cmd = parse_input(user_input)

        try:
            if cmd["action"] == "list":
                # Show list of books in library
                console.print(Panel(list_books_local(), title="📚 Library", style="green"))

            elif cmd["action"] == "search":
                # Search for a book by title
                console.print(Panel(search_books_local(cmd.get("query","")), title="🔎 Search Result", style="green"))

            elif cmd["action"] == "availability":
                # Check copies available for a book
                console.print(Panel(availability_local(cmd.get("query",""), ctx), title="📦 Availability", style="green"))

            elif cmd["action"] == "generate":
                # Generate a new book (default 10,000 words)
                topic = cmd.get("query","")
                console.print(Text(f"🧠 Generating book on '{topic}' (default 10000 words)...", style="bold yellow"))
                md = generate_book_with_llm(topic, 10000)
                preview_and_save_book(md, suggested_title=topic)

            else:
                # Fallback: Unrecognized command
                console.print(Panel(
                    "❌ Command not recognized. Try 'list books', 'do you have <title>', "
                    "'check availability <title>', or 'write me a book on <topic>'",
                    style="yellow"
                ))

        # ------------------ Error Handling ------------------
        except InputGuardrailTripwireTriggered:
            console.print(Panel("[bold red]❌ That doesn't look like a library request. Ask about books or generate a book.[/]", style="red"))
        except Exception as e:
            console.print(Panel(f"[bold red]Unexpected error: {e}[/]", style="red"))

# ------------------ Local Helper Functions ------------------

# Helper: List all books with available copies
def list_books_local() -> str:
    return "OK. I have the following books: " + ", ".join([f"{title.title()} ({copies} copies)" for title, copies in BOOK_DB.items()]) + "."

# Helper: Search for books locally
def search_books_local(q: str) -> str:
    ql = q.lower().strip()
    matches = [t.title() for t in BOOK_DB.keys() if ql in t]
    if not matches:
        # Use fuzzy matching if exact match fails
        close = get_close_matches(ql, BOOK_DB.keys(), n=5, cutoff=0.6)
        matches = [t.title() for t in close]
    return f"I found: {', '.join(matches)}." if matches else f"No exact match for '{q}'. You can ask me to generate a full book."

# Helper: Check availability (requires membership)
def availability_local(title: str, ctx: UserContext) -> str:
    member_id = ctx.member_id
    if not member_id or member_id not in MEMBERS_DB:
        return "Not a registered member. Register to check availability."
    close = get_close_matches(title.lower(), BOOK_DB.keys(), n=1, cutoff=0.6)
    if not close:
        return f"No copies found for '{title}'."
    t = close[0]
    return f"{t.title()} — {BOOK_DB.get(t,0)} copies available."

# ------------------ Run ------------------
if __name__ == "__main__":
    main()