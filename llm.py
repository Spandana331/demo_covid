import google.generativeai as genai

genai.configure(api_key="AIzaSyD9l5uISBvyABWoXHn019IG64ehCxafzpI")

model = genai.GenerativeModel(model_name="gemini-2.0-flash")
chat = model.start_chat(history=[])

while True:
    prmt = input("You: ")
    if prmt.lower() == "exit":
        break
    res = chat.send_message(prmt)
    print("Bot:", res.text)