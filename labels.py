import pandas as pd

rows = []

groups = [
    ('C', 'mature', 0),
    ('B', 'semi-mature', 90),
    ('A', 'immature', 180)
]

views = ['front', 'side', 'back']

for group_code, ripeness_label, start_idx in groups:
    for i in range(30):  # 30 strawberries per group
        fruit_id = f'{group_code}{i+1}'
        for v in range(3):
            image_index = start_idx + i * 3 + v + 1
            image_name = f'Strawberry{image_index:03d}.jpg'
            view = views[v]
            rows.append([image_name, fruit_id, view, ripeness_label])

df = pd.DataFrame(rows, columns=['image_name', 'fruit_id', 'view', 'ripeness'])
df.to_csv('labels.csv', index=False)
print("✅ labels.csv saved successfully.")
