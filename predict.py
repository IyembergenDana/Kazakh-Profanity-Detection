"""Predict on new comments with the saved model (no retraining needed).

    python predict.py 'тауар өте жақсы, рахмет'      # one or more comments as arguments
    python predict.py                                 # interactive: type a comment, Enter
"""
import sys

from src.model import load_model, predict


def main():
    pipeline, threshold = load_model()
    print(f"decision threshold = {threshold:.3f}  (label 1 = Kazakh profanity present)")

    def show(text):
        label, prob = predict(text, pipeline, threshold)
        print(f"label={label}  probability={prob:.3f}  | {text}")

    if len(sys.argv) > 1:
        for text in sys.argv[1:]:
            show(text)
    else:
        print("Type a comment and press Enter (empty line to quit).")
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                break
            show(text)


if __name__ == "__main__":
    main()
