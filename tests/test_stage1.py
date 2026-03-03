from src.stage1_model import load_stage1, predict_stage1

tfidf, model = load_stage1("models/stage1_binary")

tests = [
    "SELECT * FROM users WHERE id=1 OR 1=1",
    "<script>alert('x')</script>",
    "search best pizza near me"
]

for t in tests:
    print(t, predict_stage1(tfidf, model, t))