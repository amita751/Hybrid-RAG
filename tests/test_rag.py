from src.embedder import model
from src.vector_store import search
from src.llm import generate_answer

question = "What is computer vision?"

query_embedding = model.encode(
    question,
    convert_to_numpy=True
)

results = search(query_embedding)

context = "\n".join(
    results["documents"][0]
)

answer = generate_answer(
    question,
    context
)

print(answer)