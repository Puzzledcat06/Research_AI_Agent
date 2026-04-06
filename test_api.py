"""Quick end-to-end test for the Research Agent API."""
import urllib.request
import json

# Health check
r = urllib.request.urlopen("http://localhost:8000/health", timeout=10)
health = json.loads(r.read())
print("=" * 50)
print("HEALTH CHECK:", health["status"])
print("=" * 50)

# Research query
payload = json.dumps({
    "query": "What is FAISS and how is it used in AI?",
    "num_sources": 4,
    "top_k": 3
}).encode()

req = urllib.request.Request(
    "http://localhost:8000/research",
    data=payload,
    headers={"Content-Type": "application/json"}
)

print("\nRunning research pipeline... (this takes ~15-20s)\n")
r = urllib.request.urlopen(req, timeout=120)
data = json.loads(r.read())

print("=" * 50)
print("RESEARCH RESULT")
print("=" * 50)
print(f"Query:      {data['query']}")
print(f"Confidence: {data['confidence']}")
print(f"Chunks:     {data['total_chunks_analyzed']}")
print(f"Time:       {data['processing_time_seconds']}s")
print(f"Sources:    {len(data['sources'])}")
for s in data["sources"]:
    print(f"  - {s['title'][:70]}")
    print(f"    {s['url'][:80]}")
print()
print("ANSWER (first 500 chars):")
print("-" * 50)
print(data["summary"][:500])
print("-" * 50)
print("\n✅ END-TO-END TEST PASSED!")
