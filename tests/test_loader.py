from src.loader import load_pdf

text = load_pdf("docs/computer vision.pdf")

print(text[:2000])