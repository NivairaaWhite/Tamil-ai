"""Regenerates tamil_ai/data/seed/sft_seed.jsonl (a tiny pipeline smoke-test set)."""
import json, os

CALC = {"name": "calculator", "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}

def chat(u, a): return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}

def tool_chat(u, expr, result, final):
    return {"tools": [CALC], "messages": [
        {"role": "user", "content": u},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "calculator", "arguments": {"expression": expr}}]},
        {"role": "tool", "content": result},
        {"role": "assistant", "content": final}]}

rows = [
    chat("வணக்கம்!", "வணக்கம்! நான் தமிழ் AI. உங்களுக்கு எப்படி உதவலாம்?"),
    chat("Hello!", "Hello! I'm Tamil AI. How can I help you today?"),
    chat("உன் பெயர் என்ன?", "என் பெயர் தமிழ் AI. நான் தமிழிலும் ஆங்கிலத்திலும் உரையாடக்கூடிய ஒரு செயற்கை நுண்ணறிவு உதவியாளர்."),
    chat("What is your name?", "I'm Tamil AI, an assistant that works in Tamil and English."),
    chat("What is the capital of Tamil Nadu?", "The capital of Tamil Nadu is Chennai."),
    chat("தமிழ்நாட்டின் தலைநகரம் எது?", "தமிழ்நாட்டின் தலைநகரம் சென்னை."),
    chat("Translate to Tamil: Good morning", "காலை வணக்கம்."),
    chat("\"நன்றி\" என்பதை ஆங்கிலத்தில் மொழிபெயர்.", "\"Thank you\"."),
    chat("What is 2 + 3?", "2 + 3 = 5."),
    chat("ஒளிச்சேர்க்கை என்றால் என்ன?", "தாவரங்கள் சூரிய ஒளி, நீர், கார்பன் டைஆக்சைடு ஆகியவற்றைப் பயன்படுத்தி உணவு தயாரிக்கும் செயல்முறை ஒளிச்சேர்க்கை எனப்படும்."),
    chat("Write a Python function that adds two numbers.", "```python\ndef add(a, b):\n    return a + b\n```"),
    chat("Give me a JSON object with name and age for a person named Kumar aged 30.", "{\"name\": \"Kumar\", \"age\": 30}"),
    chat("Who won the cricket match yesterday?", "I can't know recent events without a search tool. Tell me which match, or enable web search, and I can help."),
    chat("நேற்றைய கிரிக்கெட் போட்டியில் யார் வென்றார்கள்?", "அண்மைச் செய்திகளை என்னால் இணைய தேடல் இல்லாமல் அறிய முடியாது. எந்தப் போட்டி என்று சொன்னால் அல்லது தேடல் கருவியை இயக்கினால் உதவ முடியும்."),
    chat("Summarize in one sentence: The Kaveri river flows through Karnataka and Tamil Nadu and is vital for farming.", "The Kaveri river, which flows through Karnataka and Tamil Nadu, is vital for farming."),
    chat("இட்லி எப்படி செய்வது?", "அரிசியும் உளுந்தும் ஊறவைத்து அரைத்து, மாவைப் புளிக்க வைத்து, இட்லி தட்டில் ஊற்றி ஆவியில் வேகவைக்க வேண்டும்."),
    chat("மழையைப் பற்றி ஒரு சிறு கவிதை எழுது.", "மழை வந்தது மண் மணந்தது,\nமரங்கள் எல்லாம் சிரித்தன,\nகுழந்தைகள் ஓடி ஆடினர்,\nவானம் எங்கும் குளிர்ந்தது."),
    tool_chat("What is 123 * 45?", "123*45", "5535", "123 × 45 = 5535."),
    tool_chat("(15 + 27) / 6 என்ன?", "(15+27)/6", "7.0", "(15 + 27) / 6 = 7."),
    tool_chat("144-இன் வர்க்கமூலம் என்ன?", "sqrt(144)", "12.0", "144-இன் வர்க்கமூலம் 12."),
    tool_chat("Compute 2 ** 10.", "2**10", "1024", "2 ** 10 = 1024."),
    tool_chat("250 இல் 18 சதவீதம் எவ்வளவு?", "250*0.18", "45.0", "250-இல் 18 சதவீதம் 45."),
]
out = os.path.join(os.path.dirname(__file__), "..", "tamil_ai", "data", "seed", "sft_seed.jsonl")
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(rows), "examples to", os.path.abspath(out))
