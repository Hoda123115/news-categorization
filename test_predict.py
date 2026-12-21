from model.predict import inference

tests = [
    "Manchester United beat Chelsea 2-1 in a thrilling Premier League match",
    "Oil prices bubble to record high yesterday #39;s close",
]

for t in tests:
    result = inference(t)
    print(t)
    print("->", result["label"], "| confidence:", round(result["confidence"], 3))
    print()
