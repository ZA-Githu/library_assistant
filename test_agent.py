# ==========================
# Library Agent - Automated Testing Script
# ==========================

# Importing required modules
import asyncio  # For running asynchronous tasks
from rich.console import Console  # For colorful console output
from rich.panel import Panel  # For displaying text in styled panels

# Importing custom project components from main_libraray.py
from main_libraray import library_agent, config, UserContext, Runner

# Initialize a Rich console object for styled printing
console = Console()

# ==========================
# Async Function: run_tests
# ==========================
async def run_tests():
    """
    This function simulates automated test queries for the Library Agent system.
    It creates a fixed user context (a registered member), 
    sends a few example queries, and prints the results in styled panels.
    """

    # Creating a fixed user context (representing a registered member of the library)
    context = UserContext(name="sadiq khan", member_id="sk23001")

    # A list of sample queries to test the library agent
    queries = [
        "Search for Python Crash Course",      # Searching for a specific book
        "Check availability of Clean Code",    # Checking if a book is available
        "What are library timings?",           # Asking about library info
    ]

    # Display a title panel in the console
    console.print(
        Panel(
            "📚 [bold cyan]M.H.Z Library Agent - Automated Tests[/]",  # Title
            subtitle="Assignment Mode",  # Subtitle under the panel
            style="bright_blue"          # Panel border style
        )
    )

    # Loop through all queries and send them to the library agent
    for i, q in enumerate(queries, start=1):  # enumerate gives both index (i) and query (q)
        try:
            # Run the library agent with the current query and user context
            result = await Runner.run(library_agent, q, context=context, run_config=config)

            # Display the query and the agent’s response inside a styled panel
            console.print(
                Panel(
                    f"❓ [bold yellow]Query {i}:[/] {q}\n\n"  # Show query
                    f"🤖 [bold green]Answer:[/] {result.final_output}",  # Show AI response
                    style="cyan"  # Panel border color
                )
            )

        except Exception as e:
            # If any error occurs during processing, show error message in red panel
            console.print(
                Panel(
                    f"⚠️ Error for query '{q}': {e}", 
                    style="red"
                )
            )

# ==========================
# Entry Point
# ==========================
if __name__ == "__main__":
    # Run the async function inside an event loop
    asyncio.run(run_tests())
