"""Toy vectors demonstrate the adapter. Replace with vectors from the same model."""
from skill_router import SkillIndex

if __name__ == "__main__":
    index = SkillIndex([
        {"id": "billing", "name": "Invoice", "description": "Process payments", "vector": [1, 0]},
        {"id": "schedule", "name": "Calendar", "description": "Book a meeting", "vector": [0, 1]},
    ], min_similarity=0.5)
    result = index.search(query="Rechnung", query_vector=[0.99, 0.01], budget=200)
    print(result["context"])
