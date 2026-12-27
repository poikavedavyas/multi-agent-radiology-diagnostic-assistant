from backend.app.graph.graph import graph

result = graph.invoke({
    "file_path": "data/uploads/sample.png"
})

print(result)