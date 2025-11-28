
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from statsmodels.stats.weightstats import ztest
from scipy.stats import ttest_ind
from scipy.stats import ttest_1samp
from scipy.stats import chi2_contingency
import warnings

warnings.filterwarnings("ignore")

df = pd.read_csv(r"C:\Users\bodde\OneDrive\Real time Air Quality Index.csv",encoding='ISO-8859-1')

print("Shape of the dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nInfo:\n")
df.info()
print("\nMissing values:\n", df.isnull().sum())


df = df.drop_duplicates()

numeric_cols = df.select_dtypes(include='number').columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())


print("\nCleaned dataset info:\n")

df.to_csv('cleaned_air_quality_data.csv', index=False)

# ------------------------------------------
print("Dataset Shape:", df.shape)
print("Column Names:\n", df.columns.tolist())
print("\nData Types:\n", df.dtypes)

# ------------------------------------------
numerical = df.select_dtypes(include=[np.number])
print("\n Numerical Summary (Full):")
print(numerical.describe().T)


# ------------------------------------------
print("\n Skewness & Kurtosis:")
for col in numerical.columns:
    print(f"\n {col}")
    print(f"Skewness : {skew(df[col].dropna()):.2f}")
    print(f"Kurtosis : {kurtosis(df[col].dropna()):.2f}")


# ------------------------------------------
print("\n Central Tendency + Spread:")
for col in numerical.columns:
    col_data = df[col].dropna()
    print(f"\n {col}")
    print(f"Mean      : {col_data.mean():.2f}")
    print(f"Median    : {col_data.median():.2f}")
    print(f"Mode      : {col_data.mode().iloc[0] if not col_data.mode().empty else 'N/A'}")
    print(f"Min       : {col_data.min()}")
    print(f"Max       : {col_data.max()}")
    print(f"Range     : {col_data.max() - col_data.min()}")
    print(f"Std Dev   : {col_data.std():.2f}")

# ------------------------------------------
categorical = df.select_dtypes(include=['object'])
print("\n️ Categorical Summary:")
for col in categorical.columns:
    print(f"\n {col}")
    print(f"Unique Values : {df[col].nunique()}")
    print(f"Top Value     : {df[col].mode()[0] if not df[col].mode().empty else 'N/A'}")
    print(f"Top Frequency : {df[col].value_counts().iloc[0] if not df[col].value_counts().empty else 'N/A'}")

# ------------------------------------------
missing = df.isnull().sum()
print("\n Missing Value Report (Top):")


# ------------------------------------------
print("\n Correlation Matrix:\n")
print(numerical.corr().round(2))



# ------------------------------------------
print("\n Outlier Detection (IQR Method):")

for col in ['pollutant_avg', 'pollutant_min', 'pollutant_max']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print(f"\n Column: {col}")
    print(f"Outliers Detected: {outliers.shape[0]}")
    print(f"Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")

# ──────────────────────────────────────────────
delhi_avg = df[df['city'] == 'Delhi']['pollutant_avg'].dropna()
z_stat, p_val = ztest(delhi_avg, value=100)

print("\n Z-Test: Is Delhi's pollutant_avg significantly different from 100?")
print(f"Z-statistic = {z_stat:.2f}")
print(f"P-value     = {p_val:.4f}")

# ──────────────────────────────────────────────
delhi = df[df['city'] == 'Delhi']['pollutant_avg'].dropna()
mumbai = df[df['city'] == 'Mumbai']['pollutant_avg'].dropna()

t_stat, p_val = ttest_ind(delhi, mumbai, equal_var=False)
print("\n T-Test: Difference in pollution_avg between Delhi and Mumbai")
print(f"T-statistic = {t_stat:.2f}")
print(f"P-value     = {p_val:.4f}")
if p_val < 0.05:
    print("Result: Statistically significant difference in means (reject H0)")
else:
    print("Result: No statistically significant difference (fail to reject H0)")
    
# ──────────────────────────────────────────────
city = "Delhi"
sample_data = df[df['city'] == city]['pollutant_avg'].dropna()

population_mean = 100
t_stat, p_value = ttest_1samp(sample_data, population_mean)
print(f"\n One-Sample T-Test: Is average pollution in {city} ≠ {population_mean}?")
print(f"T-Statistic : {t_stat:.2f}")
print(f"P-Value     : {p_value:.4f}")
if p_value < 0.05:
    print(" Result: Statistically significant difference from the population mean (reject H0)")
else:
    print(" Result: No statistically significant difference (fail to reject H0)")
    
# ──────────────────────────────────────────────

contingency_table = pd.crosstab(df['state'], df['pollutant_id'])

chi2, p_val, dof, expected = chi2_contingency(contingency_table)

print("\n Chi-Square Test: Is 'state' independent of 'pollutant_id'?")
print(f"Chi2 Statistic = {chi2:.2f}")
print(f"P-value         = {p_val:.4f}")

# ──────────────────────────────────────────────
# Bar Plot - Top 10 Most Polluted Cities (by Avg)
# ──────────────────────────────────────────────
top_cities = df.groupby('city')['pollutant_avg'].mean().nlargest(10).reset_index()
plt.figure(figsize=(10, 5))
colors = ['red', 'orange', 'gold', 'green', 'blue', 'purple', 'brown', 'pink', 'cyan', 'gray']
plt.bar(top_cities['city'], top_cities['pollutant_avg'], color=colors)
plt.xlabel("City")
plt.ylabel("Average Pollutant")
plt.title("Top 10 Most Polluted Cities (Average)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ──────────────────────────────────────────────
#Histogram - Distribution of Pollution Levels
# ──────────────────────────────────────────────
plt.figure(figsize=(10, 6))
plt.hist(df['pollutant_avg'], bins=10, color='teal', edgecolor='black')
plt.xlabel("Pollutant Avg")
plt.ylabel("Frequency")
plt.title("Distribution of Pollution Levels")
plt.tight_layout()
plt.show()

# ──────────────────────────────────────────────
# Scatter Plot - Pollutant Min vs Max
# ──────────────────────────────────────────────
plt.figure(figsize=(10, 5))
plt.scatter(df['pollutant_min'], df['pollutant_max'], color='purple', alpha=0.6)
plt.xlabel("Pollutant Min")
plt.ylabel("Pollutant Max")
plt.title("Scatter Plot: Pollutant Min vs Max")
plt.grid(True)
plt.show()

# ──────────────────────────────────────────────
#Box Plot – Pollution Distribution by State
# ──────────────────────────────────────────────
plt.figure(figsize=(12, 6))
sns.boxplot(x='state', y='pollutant_avg', data=df, hue='state')
plt.title("Pollution Distribution by State (Box Plot)")
plt.xlabel("State")
plt.ylabel("Pollutant Avg")
plt.xticks(rotation=45)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()

# ──────────────────────────────────────────────
#Heatmap – Correlation Matrix of Numerical Variables
# ──────────────────────────────────────────────
plt.figure(figsize=(8, 6))
corr_matrix = df.select_dtypes(include='number').corr()
sns.heatmap(corr_matrix, annot=True, linewidths=0.5, cmap="coolwarm")
plt.title("Correlation Heatmap of Air Quality Features")
plt.show()

# ──────────────────────────────────────────────
#Pie Chart – Proportion of Records by State
# ──────────────────────────────────────────────
state_counts = df['state'].value_counts().head(6)
plt.figure(figsize=(8, 6))
plt.pie(state_counts, labels=state_counts.index, autopct='%1.1f%%', startangle=140)
plt.title("Data Distribution by State (Pie Chart)")
plt.axis('equal')
plt.show()

# ──────────────────────────────────────────────
#Donut Chart – Same with Hollow Center
# ──────────────────────────────────────────────
plt.figure(figsize=(8, 6))
wedges, texts, autotexts = plt.pie(state_counts, labels=state_counts.index, autopct='%1.1f%%', startangle=140)
centre_circle = plt.Circle((0, 0), 0.70, fc='white')
fig = plt.gcf()
fig.gca().add_artist(centre_circle)
plt.title("Data Distribution by State (Donut Chart)")
plt.axis('equal')
plt.show()

# ──────────────────────────────────────────────
#Violin Plot – Pollution Distribution for Top Cities
# ──────────────────────────────────────────────
top_city_names = df['city'].value_counts().head(6).index.tolist()
df_top_cities = df[df['city'].isin(top_city_names)]
plt.figure(figsize=(10, 6))
sns.violinplot(x='city', y='pollutant_avg', data=df_top_cities, palette='pastel')
plt.title("Pollution Distribution in Top Cities (Violin Plot)")
plt.xlabel("City")
plt.ylabel("Pollutant Avg")
plt.show()
