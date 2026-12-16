
"""
FREE AI RESEARCH AGENT
Built with LangGraph + Ollama + DuckDuckGo.

Features:
1. Research planning
2. Human approval of search queries
3. DuckDuckGo web search
4. Optional webpage extraction
5. Research analysis
6. Numbered source citations
7. Short-term memory using LangGraph
8. Long-term memory using JSON
9. Human-in-the-loop report revision
10. Automatic Markdown report generation

No paid API keys required.
"""

import json
import operator
import os
import re
import time
import uuid

from pathlib import Path
from typing import Annotated, TypedDict, Literal

from ddgs import DDGS

from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langchain_ollama import ChatOllama

from langgraph.checkpoint.memory import MemorySaver

from langgraph.graph import (
    START,
    END,
    StateGraph
)

from langgraph.types import Command, interrupt


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = os.getenv(
    "RESEARCH_MODEL",
    "llama3.2:3b"
)

FETCH_PAGES = os.getenv(
    "FETCH_PAGES",
    "0"
) == "1"

MAX_QUERIES = 4

RESULTS_PER_QUERY = 4

SOURCE_CHARS = 1200 if FETCH_PAGES else 800

MAX_REVISIONS = 2

MEMORY_FILE = Path("memory.json")

REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Initialize local LLM

llm = ChatOllama(
    model=MODEL,
    temperature=0,
    num_ctx=4096
)


# ============================================================
# RESEARCH STATE
# ============================================================

class ResearchState(TypedDict, total=False):

    topic: str

    queries: list[str]

    sources: Annotated[
        list[dict],
        operator.add
    ]

    report: str

    feedback: str

    revisions: int


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def get_text(response) -> str:

    """
    Extract text from an LLM response.
    """

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        return "\n".join(
            str(item.get("text", item))
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    return str(content)


def safe_filename(topic: str) -> str:

    """
    Convert research topic into a safe filename.
    """

    slug = re.sub(
        r"[^a-zA-Z0-9]+",
        "-",
        topic.lower()
    ).strip("-")

    return slug[:60] or "research-report"


# ============================================================
# LONG-TERM MEMORY
# ============================================================

def load_memory() -> list[dict]:

    """
    Load previous research from JSON.
    """

    if not MEMORY_FILE.exists():
        return []

    try:

        return json.loads(
            MEMORY_FILE.read_text(
                encoding="utf-8"
            )
        )

    except (
        json.JSONDecodeError,
        OSError
    ):

        return []


def save_memory(
    topic: str,
    summary: str
) -> None:

    """
    Save research summary in JSON.

    Only the latest 20 research records
    are maintained.
    """

    items = load_memory()

    items.append({

        "topic": topic,

        "summary": summary

    })

    MEMORY_FILE.write_text(

        json.dumps(
            items[-20:],
            indent=4,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )


def display_memory() -> None:

    """
    Display previous research topics.
    """

    items = load_memory()

    if not items:

        print("\nNo previous research found.")

        return

    print("\n========== RESEARCH MEMORY ==========")

    for index, item in enumerate(items, 1):

        print(f"\n{index}. {item['topic']}")

        print(f"   {item['summary']}")

    print("=====================================")


# ============================================================
# TOOL 1: WEB SEARCH
# ============================================================

def web_search(
    query: str,
    n: int = RESULTS_PER_QUERY
) -> list[dict]:

    """
    Search the web using DuckDuckGo.

    No API key required.
    """

    results = []

    with DDGS() as ddgs:

        search_results = ddgs.text(
            query,
            max_results=n
        )

        for result in search_results:

            url = result.get("href")

            if not url:
                continue

            results.append({

                "title": result.get(
                    "title",
                    "Untitled"
                ),

                "url": url,

                "content": result.get(
                    "body",
                    ""
                )

            })

    return results


# ============================================================
# TOOL 2: WEBPAGE CONTENT EXTRACTION
# ============================================================

def fetch_page_text(url: str) -> str:

    """
    Extract readable content from a webpage.

    Uses Trafilatura.
    """

    try:

        import trafilatura

        downloaded = trafilatura.fetch_url(url)

        if not downloaded:
            return ""

        extracted = trafilatura.extract(
            downloaded
        )

        return extracted or ""

    except Exception as error:

        print(
            f"Page extraction failed: {error}"
        )

        return ""


# ============================================================
# NODE 1: RESEARCH PLANNER
# ============================================================

def plan(
    state: ResearchState
) -> dict:

    """
    Generate research search queries.

    Uses previous research memory
    to avoid unnecessary repetition.
    """

    print("\n[PLANNER] Creating research plan...")

    past = load_memory()

    past_text = "\n".join(

        f"- {item['topic']}: {item['summary']}"

        for item in past[-5:]

    ) or "No previous research."

    response = llm.invoke([

        SystemMessage(

            content=(

                "You are an expert research planner. "

                "Generate exactly 4 useful web search queries. "

                "Each query must be on a separate line. "

                "Do not include numbering, explanations, "
                "headings or markdown."

            )

        ),

        HumanMessage(

            content=(

                f"Research topic: {state['topic']}\n\n"

                f"Previous research:\n{past_text}\n\n"

                "Create diverse and relevant search queries."

            )

        )

    ])

    output = get_text(response)

    queries = []

    for line in output.splitlines():

        line = re.sub(
            r"^\s*(?:[-*]|\d+[.)])\s*",
            "",
            line
        ).strip().strip("\"'")

        if len(line) > 3:

            queries.append(line)

    if not queries:

        queries = [state["topic"]]

    queries = list(dict.fromkeys(queries))

    queries = queries[:MAX_QUERIES]

    print("\n[PLANNER] Research queries generated.")

    return {

        "queries": queries,

        "revisions": 0,

        "feedback": ""

    }


# ============================================================
# NODE 2: HUMAN REVIEW OF RESEARCH PLAN
# ============================================================

def human_review_plan(
    state: ResearchState
) -> Command[Literal["search"]]:

    """
    Ask the user to approve or edit
    the research queries.
    """

    decision = interrupt({

        "type": "plan_review",

        "message": "Review the research queries.",

        "queries": state["queries"]

    })

    if not isinstance(decision, dict):
        decision = {}

    if (

        decision.get("action") == "edit"

        and decision.get("queries")

    ):

        edited_queries = decision["queries"]

        if isinstance(edited_queries, list):

            edited_queries = [

                str(query).strip()

                for query in edited_queries

                if str(query).strip()

            ]

            if edited_queries:

                return Command(

                    goto="search",

                    update={

                        "queries": edited_queries[
                            :MAX_QUERIES
                        ]

                    }

                )

    return Command(goto="search")


# ============================================================
# NODE 3: SEARCH ENGINE
# ============================================================

def search(
    state: ResearchState
) -> dict:

    """
    Execute all research queries.

    Collect unique sources and assign IDs.
    """

    print("\n[SEARCH] Searching the web...")

    existing_sources = state.get(
        "sources",
        []
    )

    seen = {

        source["url"]

        for source in existing_sources

    }

    found = []

    for query in state["queries"]:

        print(f"\nSearching: {query}")

        try:

            results = web_search(query)

        except Exception as error:

            print(
                f"Search failed: {error}"
            )

            continue

        for result in results:

            url = result["url"]

            if url in seen:
                continue

            seen.add(url)

            content = result["content"]

            if FETCH_PAGES:

                full_content = fetch_page_text(url)

                if len(full_content) > len(content):

                    content = full_content

            source_id = (

                len(existing_sources)

                + len(found)

                + 1

            )

            found.append({

                "id": source_id,

                "title": result["title"],

                "url": url,

                "content": content[:SOURCE_CHARS]

            })

        # Small delay between search queries

        time.sleep(1)

    print(
        f"\n[SEARCH] Found {len(found)} new sources."
    )

    return {

        "sources": found

    }


# ============================================================
# NODE 4: RESEARCH ANALYZER
# ============================================================

def analyze(
    state: ResearchState
) -> dict:

    """
    Analyze collected sources.

    Generate a structured research report
    with numbered citations.
    """

    print("\n[ANALYZER] Analyzing research sources...")

    sources = state.get(
        "sources",
        []
    )

    if not sources:

        return {

            "report": (

                "No sources were found.\n\n"

                "Try different search queries or "
                "check your internet connection."

            )

        }

    source_block = "\n\n".join(

        f"""

        [{source['id']}]

        Title: {source['title']}

        URL: {source['url']}

        Content:
        {source['content']}

        """

        for source in sources

    )

    system_prompt = """

    You are an expert research analyst.

    Your job is to create accurate and useful
    research reports.

    STRICT RULES:

    1. Use ONLY the provided research sources.

    2. Cite factual claims using [n] markers.

    3. Citation numbers must match source IDs.

    4. Never invent statistics, facts or references.

    5. If evidence is insufficient, clearly say so.

    6. If sources disagree, explain the disagreement.

    7. Distinguish evidence from interpretation.

    8. Do not create fake citations.

    9. Do not add your own sources list.
       The program adds it automatically.

    """

    prompt = f"""

    Research Topic:
    {state['topic']}

    Research Sources:
    {source_block}

    """

    if state.get("feedback"):

        prompt += f"""

        Previous Report:
        {state['report']}

        Reviewer Feedback:
        {state['feedback']}

        Rewrite and improve the report
        according to the feedback.

        """

    else:

        prompt += """

        Create a detailed Markdown report
        using the following sections:

        1. Executive Summary

        2. Key Findings

        3. Detailed Analysis

        4. Evidence and Observations

        5. Limitations

        6. Open Questions

        7. Conclusion

        Cite factual statements using [n].

        """

    response = llm.invoke([

        SystemMessage(
            content=system_prompt
        ),

        HumanMessage(
            content=prompt
        )

    ])

    report_body = get_text(response)

    # Extract citations used in report

    cited_ids = {

        int(number)

        for number in re.findall(
            r"\[(\d+)\]",
            report_body
        )

    }

    # Keep only valid source references

    references = []

    for source in sources:

        if source["id"] in cited_ids:

            references.append(

                f"[{source['id']}] "
                f"{source['title']}\n"
                f"URL: {source['url']}"

            )

    if references:

        source_section = "\n\n".join(
            references
        )

    else:

        source_section = (
            "No valid source citations were identified."
        )

    final_report = (

        report_body

        + "\n\n## Sources\n\n"

        + source_section

    )

    print("\n[ANALYZER] Research report generated.")

    return {

        "report": final_report

    }


# ============================================================
# NODE 5: HUMAN REVIEW OF REPORT
# ============================================================

def human_review_report(
    state: ResearchState
) -> Command[Literal["analyze", "__end__"]]:

    """
    Allow the user to approve or revise
    the research report.
    """

    decision = interrupt({

        "type": "report_review",

        "message": "Review the generated report.",

        "report": state["report"],

        "revision_number": state.get(
            "revisions",
            0
        )

    })

    if not isinstance(decision, dict):
        decision = {}

    # User requests revision

    if (

        decision.get("action") == "revise"

        and state.get("revisions", 0) < MAX_REVISIONS

    ):

        feedback = str(
            decision.get("feedback", "")
        ).strip()

        if not feedback:

            feedback = (
                "Improve the clarity, structure "
                "and evidence of the report."
            )

        print("\n[REVIEW] Revising the report...")

        return Command(

            goto="analyze",

            update={

                "feedback": feedback,

                "revisions": (
                    state.get("revisions", 0) + 1
                )

            }

        )

    # Save approved report

    topic = state["topic"]

    filename = safe_filename(topic)

    report_path = REPORT_DIR / f"{filename}.md"

    report_path.write_text(

        f"# {topic}\n\n{state['report']}\n",

        encoding="utf-8"

    )

    print(
        f"\n[REPORT] Saved successfully: {report_path}"
    )

    # Generate memory summary

    try:

        summary_response = llm.invoke(

            [

                SystemMessage(

                    content=(

                        "Summarize the research report "
                        "in one concise sentence."

                    )

                ),

                HumanMessage(

                    content=state["report"][:3000]

                )

            ]

        )

        summary = get_text(
            summary_response
        ).strip()

    except Exception:

        summary = (
            f"Research completed on {topic}."
        )

    save_memory(
        topic,
        summary
    )

    print(
        "\n[MEMORY] Long-term memory updated."
    )

    return Command(goto=END)


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_graph():

    """
    Construct the LangGraph workflow.
    """

    graph = StateGraph(
        ResearchState
    )

    # Register nodes

    graph.add_node(
        "plan",
        plan
    )

    graph.add_node(
        "human_review_plan",
        human_review_plan
    )

    graph.add_node(
        "search",
        search
    )

    graph.add_node(
        "analyze",
        analyze
    )

    graph.add_node(
        "human_review_report",
        human_review_report
    )

    # Define workflow edges

    graph.add_edge(
        START,
        "plan"
    )

    graph.add_edge(
        "plan",
        "human_review_plan"
    )

    graph.add_edge(
        "search",
        "analyze"
    )

    graph.add_edge(
        "analyze",
        "human_review_report"
    )

    # Command handles conditional routing
    # from both human review nodes.

    # Checkpointer provides short-term
    # conversational memory during this run.

    checkpointer = MemorySaver()

    return graph.compile(
        checkpointer=checkpointer
    )


# ============================================================
# HUMAN INTERACTION
# ============================================================

def handle_interrupt(
    payload: dict
) -> dict:

    """
    Handle user interaction
    when LangGraph pauses.
    """

    if payload["type"] == "plan_review":

        print(
            "\n========== RESEARCH PLAN =========="
        )

        for index, query in enumerate(
            payload["queries"],
            1
        ):

            print(
                f"{index}. {query}"
            )

        print(
            "\n[a] Approve"
            "\n[e] Edit queries"
        )

        choice = input(
            "\nYour choice: "
        ).strip().lower()

        if choice == "e":

            print(
                "\nEnter new queries."
            )

            print(
                "Press Enter on an empty line to finish."
            )

            queries = []

            while True:

                line = input("> ").strip()

                if not line:
                    break

                queries.append(line)

            if queries:

                return {

                    "action": "edit",

                    "queries": queries

                }

        return {

            "action": "approve"

        }

    # Report review

    print(
        "\n========== GENERATED REPORT =========="
    )

    print(
        payload["report"]
    )

    print(
        "\n======================================="
    )

    print(
        "\n[a] Approve report"
        "\n[r] Revise report"
    )

    choice = input(
        "\nYour choice: "
    ).strip().lower()

    if choice == "r":

        if payload.get(
            "revision_number",
            0
        ) >= MAX_REVISIONS:

            print(
                "\nMaximum revisions reached. "
                "Approving the current report."
            )

            return {

                "action": "approve"

            }

        feedback = input(
            "\nWhat should be improved? "
        ).strip()

        return {

            "action": "revise",

            "feedback": feedback

        }

    return {

        "action": "approve"

    }


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    """
    Start the AI Research Agent.
    """

    print("\n" + "=" * 60)

    print("             AI RESEARCH AGENT")

    print("       LANGGRAPH + OLLAMA + DDGS")

    print("=" * 60)

    print("\n1. Start new research")

    print("2. View previous research memory")

    print("3. Exit")

    choice = input(
        "\nSelect option: "
    ).strip()

    if choice == "2":

        display_memory()

        return

    if choice == "3":

        print(
            "\nExiting Research Agent..."
        )

        return

    if choice != "1":

        print(
            "\nInvalid choice."
        )

        return

    topic = input(
        "\nEnter research topic: "
    ).strip()

    if not topic:

        print(
            "\nResearch topic cannot be empty."
        )

        return

    # Build the graph

    graph = build_graph()

    # Unique thread ID for this research session

    thread_id = str(
        uuid.uuid4()
    )

    config = {

        "configurable": {

            "thread_id": thread_id

        }

    }

    print(
        "\n[START] Starting research workflow..."
    )

    try:

        # Initial graph execution

        result = graph.invoke(

            {

                "topic": topic,

                "sources": []

            },

            config=config

        )

        # Resume execution whenever
        # a human review interrupts the graph.

        while "__interrupt__" in result:

            interrupt_payload = (

                result["__interrupt__"][0].value

            )

            answer = handle_interrupt(
                interrupt_payload
            )

            print(
                "\n[WORKFLOW] Resuming research..."
            )

            result = graph.invoke(

                Command(
                    resume=answer
                ),

                config=config

            )

        print(
            "\n" + "=" * 60
        )

        print(
            "       RESEARCH COMPLETED"
        )

        print(
            "=" * 60
        )

        print(
            "\nReport saved inside the reports folder."
        )

        print(
            "\nResearch session ID:",
            thread_id
        )

    except KeyboardInterrupt:

        print(
            "\n\nResearch interrupted by user."
        )

    except Exception as error:

        print(
            "\n[ERROR] Research workflow failed."
        )

        print(
            f"Details: {error}"
        )

        print(
            "\nCheck that Ollama is running "
            "and the required model is installed."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
