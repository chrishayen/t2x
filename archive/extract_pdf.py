#!/usr/bin/env python3
"""Extract text from PDF using PyMuPDF with no manual formatting."""

import fitz  # PyMuPDF


def extract_text(pdf_path, output_path):
    doc = fitz.open(pdf_path)
    pages = []
    
    for page in doc:
        text = page.get_text()
        pages.append(text)
    
    full_text = "\n".join(pages)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    
    print(f"Extracted to: {output_path}")


if __name__ == "__main__":
    extract_text(
        "/home/chris/Downloads/TheMoonIsAHarshMistress.pdf",
        "/home/chris/Code/t2x/TheMoonIsAHarshMistress.txt"
    )
