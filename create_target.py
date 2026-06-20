import pandas as pd

# Load dataset
df = pd.read_csv("dataset/credit_data.csv")

# Remove unnecessary column
df.drop("Unnamed: 0", axis=1, inplace=True)

# Fill missing values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Create Risk column
# 1 = High Risk
# 0 = Low Risk

df["Risk"] = (df["Credit amount"] > 4000).astype(int)

# Save new dataset
df.to_csv("dataset/final_credit_data.csv", index=False)

print("Risk column created successfully!")
print(df.head())