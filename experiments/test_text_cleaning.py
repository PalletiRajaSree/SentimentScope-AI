from src.text_cleaning import clean_text

test_cases = [
    "This movie was <br /><br /> amazing!",
    "I didn't like this movie.",
    "This is <b>NOT</b> good!",
    "Amazing&nbsp;movie with great acting!",
    "   Too     many       spaces!   "
]

for text in test_cases:

    cleaned = clean_text(text)

    print("\nOriginal:", text)
    print("Cleaned: ", cleaned)
