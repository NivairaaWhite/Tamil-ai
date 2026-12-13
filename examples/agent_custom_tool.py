"""Give the agent your own tool.

A trained model decides when to call tools. So that this script runs without one, a scripted stand-in plays
the model: it asks for the tool once and then answers.  With a real model, pass it instead:
    agent = Agent(TamilAI.load("run/sft/model"), registry)
"""
from tamil_ai.agent import Agent, Completion, ToolRegistry

registry = ToolRegistry()


@registry.tool("temperature", "Current temperature of a Tamil Nadu city, in Celsius.",
               {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
def temperature(city: str) -> str:
    data = {"Chennai": 33, "Coimbatore": 29, "Madurai": 34}      # replace with a real lookup
    if city not in data:
        raise ValueError(f"no data for {city!r}; known: {', '.join(data)}")
    return f"{data[city]} °C"


class Scripted:
    """Stands in for the model: one tool call, then a final answer built from the tool result."""

    def complete(self, messages, tools=None, params=None):
        last = messages[-1]
        if last["role"] == "tool":
            return Completion(content=f"It is {last['content']} in Coimbatore right now.")
        return Completion(content="", tool_calls=[{"name": "temperature", "arguments": {"city": "Coimbatore"}}])


result = Agent(Scripted(), registry, max_steps=4).run("கோயம்புத்தூரில் வெப்பநிலை என்ன?")
print("answer:", result.answer)
for t in result.traces:
    print(f"  tool {t.name}({t.arguments}) -> {t.output!r} ok={t.ok}")
