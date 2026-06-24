import os

base = r"c:\Users\manik\Downloads\Formula One Cars"
teams = [
    "Ferrari F1 car",
    "McLaren F1 car",
    "Mercedes F1 car",
    "Racing Point F1 car",
    "Red Bull Racing F1 car",
    "Renault F1 car",
    "Williams F1 car"
]

valid_ext = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
total = 0

print("Image count per team:")
print("-" * 35)
for team in teams:
    folder = os.path.join(base, team)
    if os.path.exists(folder):
        count = len([f for f in os.listdir(folder) if f.endswith(valid_ext)])
        print(f"  {team}: {count}")
        total += count
    else:
        print(f"  {team}: FOLDER NOT FOUND")

print("-" * 35)
print(f"  TOTAL: {total} images")
