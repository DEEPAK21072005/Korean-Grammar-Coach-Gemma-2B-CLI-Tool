# main.py

"""
Korean Grammar Coach — Powered by Gemma 2B
Author: Deepak
Purpose: Helps Korean learners by correcting grammar and explaining mistakes in Korean, English, or both.
Submission: Google Impact Challenge via Kaggle
"""

import argparse
from transformers import pipeline
import torch

# 🔧 CLI argument parser
def parse_args():
    parser = argparse.ArgumentParser(
        description="Korean Grammar Coach — Corrects grammar and explains mistakes in Korean, English, or both."
    )
    parser.add_argument(
        "--lang",
        choices=["ko", "en", "both"],
        default="both",
        help="Choose output language: 'ko' for Korean, 'en' for English, 'both' for bilingual (default)."
    )
    return parser.parse_args()

# 🔄 Load the Gemma 2B model
def load_model():
    print("🔄 Loading Gemma 2B model...")
    pipe = pipeline(
        "text-generation",
        model="google/gemma-2b-it",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    print("✅ Model loaded successfully!\n")
    return pipe

# 🧠 Build prompt based on language preference
def build_prompt(user_input, lang):
    if lang == "ko":
        return f"""너는 한국어 문법 코치야. 사용자가 문장을 입력하면, 문법 오류를 수정하고 어떤 문법이 틀렸는지 설명해줘.

입력 문장: "{user_input}"

출력 형식:
1. 수정된 문장
2. 문법 설명
"""
    elif lang == "en":
        return f"""You are a Korean grammar coach. When a user inputs a Korean sentence, correct any grammar mistakes and explain what was wrong — in English only.

Input sentence: "{user_input}"

Output format:
1. Corrected Sentence
2. Grammar Explanation
"""
    else:  # bilingual
        return f"""너는 한국어 문법 코치야. 사용자가 문장을 입력하면, 문법 오류를 수정하고 어떤 문법이 틀렸는지 설명해줘.
출력은 한국어와 영어로 모두 제공해줘.

입력 문장: "{user_input}"

출력 형식:
1. 수정된 문장 (Corrected Sentence)
2. 문법 설명 (Grammar Explanation)
"""

# 🖥️ Run the command-line interface loop
def run_cli(pipe, lang):
    print("👋 Welcome to the Korean Grammar Coach!")
    print(f"🌐 Output language: {'Korean' if lang == 'ko' else 'English' if lang == 'en' else 'Korean + English'}")
    print("🗣️ Enter any Korean sentence. You'll get grammar corrections and explanations.")
    print("👉 Type 'exit' or 'quit' to end the session.\n")

    while True:
        user_input = input("📝 Enter a Korean sentence: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Session ended. Have a great day!")
            break
        elif not user_input:
            print("⚠️ Please enter a sentence.")
            continue

        prompt = build_prompt(user_input, lang)
        print("\n⏳ Processing...\n")
        try:
            response = pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.7)[0]["generated_text"]
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            continue

        print("📘 Result:\n")
        print(response)
        print("\n" + "-"*60 + "\n")

# 🚀 Entry point
if __name__ == "__main__":
    args = parse_args()
    pipe = load_model()
    run_cli(pipe, args.lang)

