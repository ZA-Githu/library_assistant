"""
Library Assistant using the OpenAI Agents SDK

Features:
- Searches for books
- Checks availability (only for registered members)
- Shares library timings
- Ignores/blocks non‑library queries via a Guardrail Agent

SDK Requirements covered:
- Agent
- Runner.run / Runner.run_sync
- @function_tool
- @input_guardrail
- RunContextWrapper
- dynamic_instruction
- BaseModel (Pydantic)
- ModelSettings

How to run:
1) Set OPENAI_API_KEY in your environment.
2) `pip install openai-agents pydantic python-dotenv`
3) Run: `python library_assistant_agents_sdk.py`

Notes:
- Update BOOK_DB to change inventory.
- Update MEMBERS to manage valid users.
"""
from __future__ import annotations

import asyncio
from typing import Optional, Dict
from dataclasses import dataclass

from pydantic import BaseModel, Field
from dotenv import load_dotenv

# --- OpenAI Agents SDK imports (aligns with user's earlier stack) ---
from agents import Agent, Runner, function_tool, input_guardrail, RunContextWrapper
from agents.run import RunConfig
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents import ModelSettings

load_dotenv()

# ------------------------------
# Pydantic context for the user
# ------------------------------
class UserContext(BaseModel):
    name: str = Field(..., description="User's display name")
    member_id: Optional[str] = Field(None, description="Library membership ID if registered")

# ------------------------------
# Simple in-memory data stores
# ------------------------------
BOOK_DB: Dict[str, int] = {
    # title: copies_available
    "Clean Code": 4,
    "The Pragmatic Programmer": 2,
    "Design Patterns": 0,
    "Introduction to Algorithms": 3,
    "You Don't Know JS": 5,
}

# Registered members (for demo)
MEMBERS = {
    # member_id: name
    "LIB-001": "Sadiq Khan",
    "LIB-777": "Ayesha Siddiqui",
}

LIBRARY_TIMINGS = (
    "Monday–Saturday: 9:00 AM – 7:00 PM\n"
    "Sunday: 11:00 AM – 4:00 PM\n"
    "Public Holidays: Closed"
)

# ------------------------------------------------------
# Guardrail Agent: Detects & blocks non-library queries
# ------------------------------------------------------
# A lightweight agent that classifies if a query is library-related.

guardrail_agent = Agent(
    name="guardrail-agent",
    instructions=(
        "You are a strict gatekeeper. Allow only queries about library operations, "
        "book search, availability, or timings. If the message is not library-related, "
        "respond with BLOCK. Otherwise respond with ALLOW. Reply with a single word: ALLOW or BLOCK."
    ),
    model=OpenAIChatCompletionsModel(name="gpt-5.1-mini"),
    model_settings=ModelSettings(temperature=0),
)

@input_guardrail
def guard_non_library(ctx: RunContextWrapper, user_message: str) -> None:
    """Stops the run when the message is not library-related.

    Uses the guardrail_agent; if it says BLOCK we raise to halt the run.
    """
    verdict = guardrail_agent.run_sync(
        messages=[{"role": "user", "content": user_message}],
        config=RunConfig(max_steps=1),
    ).output_text.strip().upper()

    if verdict != "ALLOW":
        raise RuntimeError(
            "This assistant only handles library-related requests (book search, availability, timings)."
        )

# ------------------------------------------------------
# Helper: membership validation with RunContextWrapper
# ------------------------------------------------------
@function_tool(name="check_membership", description="Validate if current user is a registered library member.")
def check_membership(ctx: RunContextWrapper) -> bool:
    """Returns True if the user's member_id is valid in our MEMBERS registry."""
    user: UserContext = ctx.user_context  # Provided via Runner when we start the run
    if user.member_id and user.member_id in MEMBERS:
        return True
    return False

# ------------------------------------------------------
# Function Tools that operate on BOOK_DB
# ------------------------------------------------------
@function_tool(
    name="search_book",
    description="Search for a book title. Returns True if the book exists, else False.",
)
def search_book(ctx: RunContextWrapper, title: str) -> bool:
    _ = ctx  # ctx available for future telemetry
    normalized = title.strip().lower()
    return any(b.lower() == normalized for b in BOOK_DB.keys())

@function_tool(
    name="check_availability",
    description="Check how many copies of a given title are currently available. Requires valid membership.",
)
def check_availability(ctx: RunContextWrapper, title: str) -> int:
    # Only proceed if membership is valid
    if not check_membership(ctx):
        raise PermissionError("Availability is restricted to registered members only. Please provide a valid member_id.")

    normalized = title.strip().lower()
    for book, copies in BOOK_DB.items():
        if book.lower() == normalized:
            return int(copies)
    # If the book doesn't exist, make that explicit
    raise ValueError("Book not found in catalog.")

@function_tool(
    name="library_timings",
    description="Return today's library opening hours and general schedule.",
)
def library_timings(ctx: RunContextWrapper) -> str:  # noqa: D401
    return LIBRARY_TIMINGS

# ------------------------------------------------------
# Dynamic instruction for personalization
# ------------------------------------------------------

def make_dynamic_instruction(ctx: RunContextWrapper) -> str:
    user: UserContext = ctx.user_context
    greeting = f"Address the user by name: {user.name}. "
    membership = (
        "They are a registered member; allowed to use availability checks."
        if user.member_id and user.member_id in MEMBERS
        else "They are not validated; availability checks must request a valid member_id first."
    )
    chaining_hint = (
        "If the user asks to both search and check availability in one message, call 'search_book' first. "
        "If the book exists and the user is a valid member, call 'check_availability'."
    )
    return f"{greeting}{membership} {chaining_hint}"

# ------------------------------------------------------
# Main Library Agent
# ------------------------------------------------------

library_agent = Agent(
    name="library-agent",
    instructions=(
        "You are a helpful Library Assistant. You can: 1) search for books, 2) check availability for "
        "validated members only, and 3) provide library timings. Be concise and professional."
    ),
    model=OpenAIChatCompletionsModel(name="gpt-5.1-mini"),
    model_settings=ModelSettings(temperature=0.2),
    tools=[search_book, check_availability, library_timings, check_membership],
    dynamic_instruction=make_dynamic_instruction,
    guardrails=[guard_non_library],
)

# ------------------------------------------------------
# Runner helpers
# ------------------------------------------------------

def build_runner(user: UserContext) -> Runner:
    return Runner(agent=library_agent, user_context=user)

# ------------------------------------------------------
# Demo flows (sync and async) using Runner.run_sync and Runner.run
# ------------------------------------------------------

def demo_sync():
    print("\n=== SYNC RUN EXAMPLES ===")

    # Valid member: can check availability
    user = UserContext(name="Sadiq Khan", member_id="LIB-001")
    runner = build_runner(user)

    # Multiple-tools handling in one ask
    out = runner.run_sync(
        "Find 'The Pragmatic Programmer' and tell me if copies are available.",
        config=RunConfig(max_steps=8),
    )
    print("\n[Member Query]", out.output_text)

    # Non-library question should be blocked by guardrail
    try:
        out = runner.run_sync("What's the weather today?", config=RunConfig(max_steps=2))
        print("[Non-Library Query]", out.output_text)
    except Exception as e:
        print("[Non-Library Blocked]", str(e))

    # Non-member: can search but cannot check availability
    user2 = UserContext(name="Guest User", member_id=None)
    runner2 = build_runner(user2)
    try:
        out2 = runner2.run_sync(
            "Do you have 'Design Patterns' and how many copies are available?",
            config=RunConfig(max_steps=8),
        )
        print("\n[Guest Query]", out2.output_text)
    except Exception as e:
        print("[Guest Availability Blocked]", str(e))

async def demo_async():
    print("\n=== ASYNC RUN EXAMPLES ===")

    user = UserContext(name="Ayesha Siddiqui", member_id="LIB-777")
    runner = build_runner(user)

    # Ask for timings (single tool call)
    out = await runner.run(
        "What are the library timings today?",
        config=RunConfig(max_steps=4),
    )
    print("[Timings]", out.output_text)

    # Chained: search + availability (member allowed)
    out2 = await runner.run(
        "Please check if 'Clean Code' is in the catalog and how many copies are in stock.",
        config=RunConfig(max_steps=8),
    )
    print("[Chained Tools]", out2.output_text)

# ------------------------------------------------------
# Entrypoint
# ------------------------------------------------------
if __name__ == "__main__":
    demo_sync()
    asyncio.run(demo_async())
