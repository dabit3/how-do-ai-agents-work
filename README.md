## How do AI Agents Work?

An **AI agent** is a program that uses an AI model to decide what to do next, then takes actions through tools, observes the results, and repeats until it finishes a goal.

A normal chatbot is roughly:

```text
user message -> AI response
```

An agent is more like:

```text
goal -> think/decide -> use tool -> observe result -> decide next step -> ... -> final answer
```

The key difference is **agency**: the AI is not just producing text; it is controlling a loop that can call functions, inspect outputs, update state, and make progress toward a task.

For a developer, the simplest mental model is:

```text
An AI agent = LLM + tools + state + loop
```

Where:

```text
LLM    = the reasoning/decision engine
tools  = functions it can call
state  = what it knows so far
loop   = repeated observe -> decide -> act
```

For example, suppose the user says:

> “Find the cheapest flight to Tokyo next Friday and email me the best option.”

A non-agent chatbot might say:

> “Here are some tips for finding cheap flights.”

An agent could:

1. Search flight APIs.
2. Compare prices.
3. Check dates.
4. Pick the best result.
5. Draft an email.
6. Send it, assuming it has permission.

The agent is not magical. It is usually just code like this:

```python
goal = "Find the cheapest flight to Tokyo next Friday"

state = {
    "goal": goal,
    "steps_taken": [],
    "known_info": {}
}

while not done:
    decision = llm.decide(
        goal=goal,
        state=state,
        available_tools=["search_flights", "compare_prices", "send_email"]
    )

    if decision.type == "tool_call":
        result = call_tool(decision.tool_name, decision.args)
        state["steps_taken"].append(decision)
        state["known_info"][decision.tool_name] = result

    elif decision.type == "final_answer":
        done = True
        return decision.message
```

That is the core idea.

The AI model does not directly “do” things. Your program exposes tools, like:

```python
def search_docs(query: str) -> list:
    ...

def create_ticket(title: str, body: str) -> str:
    ...

def run_sql(query: str) -> list:
    ...

def send_email(to: str, subject: str, body: str) -> None:
    ...
```

Then the model chooses when and how to call them.

A practical agent usually has these parts:

```text
1. Goal
   What is the agent trying to accomplish?

2. Tools
   What actions is it allowed to take?

3. Instructions
   How should it behave? What should it avoid?

4. Memory / state
   What has happened so far?

5. Control loop
   Should it continue, stop, retry, ask for help, or call another tool?

6. Guardrails
   What requires confirmation? What is forbidden? What needs validation?
```

A minimal agent might be:

```python
tools = {
    "search_docs": search_docs,
    "create_ticket": create_ticket,
}

messages = [
    {
        "role": "system",
        "content": """
        You are a support engineering agent.
        Your job is to answer user questions by searching docs.
        If the docs reveal a product bug, create a ticket.
        Do not create tickets unless there is clear evidence.
        """
    },
    {
        "role": "user",
        "content": "Users are reporting that password reset emails never arrive."
    }
]

while True:
    response = call_llm(messages, tools=tools)

    if response.tool_call:
        tool_name = response.tool_call.name
        args = response.tool_call.args

        result = tools[tool_name](**args)

        messages.append(response)
        messages.append({
            "role": "tool",
            "name": tool_name,
            "content": result
        })

    else:
        print(response.content)
        break
```

The important thing is that the model is inside a **feedback loop**. It makes a decision, gets new information, and then decides again.

A useful way to think about it:

```text
A script follows instructions you wrote ahead of time.
An agent figures out which instructions to run next.
```

But you still own the boundaries. The agent should not have unlimited freedom. Good agents are usually constrained:

```text
Bad:
“Do whatever is needed to fix production.”

Better:
“You may inspect logs, query metrics, and suggest a fix.
You may not deploy code or restart services without approval.”
```

So, to start building one, do this:

```text
Pick one narrow goal.
Give the agent 2–5 tools.
Keep state between tool calls.
Let the model choose the next action.
Stop when the model returns a final answer.
Add validation and permission checks around risky actions.
```

The smallest useful agent is not a sci-fi autonomous worker. It is a loop around an LLM that lets it use your functions to make progress on a task.
