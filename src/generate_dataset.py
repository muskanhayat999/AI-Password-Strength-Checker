
import random
import string
from pathlib import Path

import pandas as pd

random.seed(42)

NUMBER_OF_RECORDS = 5000

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

COMMON_PATTERNS = [
    "password", "admin", "qwerty", "welcome", "123456"
]

def generate_example():
    category = random.choice(["Weak", "Medium", "Strong"])

    if category == "Weak":
        length = random.randint(4, 9)
        chars = random.choices(
            string.ascii_lowercase + string.digits,
            k=length
        )
        if random.random() < 0.3:
            chars = list(random.choice(COMMON_PATTERNS))

    elif category == "Medium":
        length = random.randint(8, 14)
        pool = string.ascii_letters + string.digits
        chars = random.choices(pool, k=length)

    else:
        length = random.randint(15, 24)
        pool = string.ascii_letters + string.digits + "!@#$%&*?"
        chars = random.choices(pool, k=length)

    password = "".join(chars)

    return {
        "length": len(password),
        "uppercase_count": sum(c.isupper() for c in password),
        "lowercase_count": sum(c.islower() for c in password),
        "digit_count": sum(c.isdigit() for c in password),
        "special_char_count": sum(
            not c.isalnum() for c in password
        ),
        "repetition_ratio": (
            (len(password) - len(set(password))) / len(password)
        ),
        "common_pattern_flag": int(
            any(p in password.lower() for p in COMMON_PATTERNS)
        ),
        "strength": category
    }

records = [generate_example() for _ in range(NUMBER_OF_RECORDS)]

df = pd.DataFrame(records)

output_file = DATA_DIR / "password_features.csv"
df.to_csv(output_file, index=False)

print("Improved dataset generated successfully!")
print("Total records:", len(df))
print("\nClass distribution:")
print(df["strength"].value_counts())
print("\nSaved to:", output_file)
