"""The high-level Python API.   python examples/python_api.py run/sft/model"""
import sys

from tamil_ai import TamilAI

ai = TamilAI.load(sys.argv[1] if len(sys.argv) > 1 else "demo-run/sft/model")
print("model:", ai.info()["parameters_h"], "parameters on", ai.info()["device"])

print("\n-- chat")
print(ai.chat("வணக்கம்!", temperature=0.2, max_new_tokens=60))

print("\n-- streaming")
for piece in ai.stream("What is the capital of Tamil Nadu?", temperature=0, max_new_tokens=40):
    print(piece, end="", flush=True)
print()

print("\n-- JSON mode (syntax is guaranteed, content is up to the model)")
print(ai.chat("Give a city and a state.", json_mode=True, temperature=0.5, max_new_tokens=80, seed=1))

print("\n-- embeddings")
vectors = ai.embed(["வணக்கம்", "hello", "வணக்கம்"])
print(tuple(vectors.shape), "same text -> cosine", round(float(vectors[0] @ vectors[2]), 3))

print("\n-- agent with the default tools")
result = ai.agent(max_steps=3).run("What is 123 * 45?")
print(result.answer, "| steps:", result.steps, "| finish:", result.finish_reason)
