from flask import Flask
from PyPDF2 import PdfReader
from ollama import Client
app = Flask(__name__)

@app.route("/")
def hello():
    return "Hello Python api!"

@app.route("/extractPdf")
def extractPdf():
    reader = PdfReader("./data/Test2.pdf")
    page = reader.pages[0]
    content = page.extract_text()
    client = Client(host='host.docker.internal:11434')
    response = client.chat(
        model='llama3:8b',
        messages=[
            {'role': 'user', 'content': 'Explain large language models in simple terms.'},
        ],
    )

    return response['message']['content']

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)

