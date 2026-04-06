from prompt_lab import Prompt, evaluate, optimize, ab_test

# Version a prompt
p = Prompt(name="extractor", template="Extract: {{text}}", commit_message="v1")

# Evaluate it
report = evaluate(p, "data/test.json", model="gpt-4o")
print(report.summary())

# Optimize it
result = optimize(p, "data/test.json", method="llm", metric="accuracy")
print(result.best_prompt.version)

# Compare two versions statistically
ab = ab_test(p_v1, p_v4, "data/test.json", model="gpt-4o")
print(ab.summary())          # winner, p-value, all metrics