from app.rag import answer_question

# Replace these with questions whose expected answers are known from your test corpus.
TEST_CASES = [
    {
        "question": "What is the purpose of the knowledge base?",
        "expected_source": "company_handbook.md",
    },
]

if __name__ == "__main__":
    print("Running smoke evaluation...\n")
    for case in TEST_CASES:
        result = answer_question(case["question"])
        sources = [s["source"] for s in result["sources"]]
        passed = case["expected_source"] in sources
        print(f"PASS={passed} | {case['question']}")
        print(result["answer"])
        print(f"Sources: {sources}\n")
