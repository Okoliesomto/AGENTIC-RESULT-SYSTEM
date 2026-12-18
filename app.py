from flask import Flask, request, jsonify
from main import build_sample_df, AgenticResultSystem
from flask_cors import CORS   

app = Flask(__name__)
CORS(app)


df = build_sample_df()
system = AgenticResultSystem(df)

@app.route("/api/health")
def health():
    return {"status": "ok"}

@app.route("/api/query", methods=["POST"])
def query():
    data = request.json
    user_query = data.get("query", "")

    parsed = system.parser.parse(user_query)
    raw = system.fetcher.fetch(parsed)
    analyzed = system.analyzer.analyze(raw)

    return jsonify(analyzed)

if __name__ == "__main__":
    app.run(port=8000)