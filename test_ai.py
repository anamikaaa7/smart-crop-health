from transformers import pipeline

classifier = pipeline(
    "image-classification",
    model="kimcomehome/plantvillage-vit-leaf-disease"
)

image_path = "static/uploads/test_leaf.jpg"

result = classifier(image_path)

print(result)