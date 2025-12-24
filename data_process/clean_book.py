import re

# ---------------------------------------------------
# REMOVE PRAISE / REVIEW SECTIONS (if present)
# ---------------------------------------------------
def remove_review_section(text):
    pattern = r"PRAISE FOR.*?Not everyone in this world has the fate"
    return re.sub(pattern, "Not everyone in this world has the fate",
                  text, flags=re.DOTALL | re.IGNORECASE)

# ---------------------------------------------------
# REMOVE REVIEWER CREDITS (e.g. —Times)
# ---------------------------------------------------
def remove_reviewer_credits(text):
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"\b\d{1,3}\b(?=\s*\n)", "", text)
    return re.sub(r"\s*—[^\n]+", "", text)

# ---------------------------------------------------
# FIX BROKEN PARAGRAPH SPLITS (OCR issues)
# Merge lines that are not true paragraph breaks
# ---------------------------------------------------
def merge_broken_paragraphs(text):
    text = re.sub(r"\s*—[^\n]+", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"(?<![.!?])\n(?!\n)", " ", text)

# ---------------------------------------------------
# NORMALIZE QUOTES & HYPHENS
# ---------------------------------------------------
def normalize_quotes_hyphens(text):
    text = text.replace("“", "\"").replace("”", "\"")
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("–", "-").replace("—", "-")
    return text

# ---------------------------------------------------
# CLEAN DIALOGUE CHAT-LIKE NOISE
# ---------------------------------------------------
def clean_dialogue_block(text):
    # Normalize repeated punctuation
    text = re.sub(r"([?!])\1{2,}", r"\1", text)

    # Reduce stretched letters (e.g. Huuuu → Hu)
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)

    # Normalize speaker tags spacing
    text = re.sub(r"\s*:\s*", ": ", text)

    # Expand basic abbreviations
    replacements = {
        r"\b[Rr]\s*u\b": "are you",
        r"\bU\b": "you",
        r"\bu\b": "you",
        r"\bR\b": "are",
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)

    # Decensor neutral profanity
    text = re.sub(r"f\*+\w*", "freaking", text, flags=re.IGNORECASE)

    # Remove meta-cheering lines
    text = re.sub(r"Everybody:.*$", "", text, flags=re.MULTILINE)

    return text

# ---------------------------------------------------
# REMOVE EXTRA WHITESPACE
# ---------------------------------------------------
def normalize_spaces(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace multiple newlines with a single space
    text = re.sub(r"\n+", " ", text)
    # Remove repeated spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()
    #return text.strip()

# ---------------------------------------------------
# FULL CLEANING PIPELINE FOR A BOOK/CHAPTER
# ---------------------------------------------------
def clean_text_pipeline(text):
    text = remove_review_section(text)
    text = remove_reviewer_credits(text)
    text = normalize_quotes_hyphens(text)
    text = merge_broken_paragraphs(text)
    text = clean_dialogue_block(text)
    text = normalize_spaces(text)
    return text

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python clean_book.py input.txt output.txt")
        sys.exit(1)

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        raw = f.read()

    cleaned = clean_text_pipeline(raw)

    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(cleaned)

    print("Done! Cleaned text saved to:", sys.argv[2])
