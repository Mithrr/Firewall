from src.cascade import firewall_predict

tests = [
    "SELECT * FROM users WHERE id=1 OR 1=1",
    "<script>alert('x')</script>",
    "search best pizza near me"
]

for t in tests:
    result = firewall_predict(t)
    print(t)
    print(result)
    print("-" * 60)