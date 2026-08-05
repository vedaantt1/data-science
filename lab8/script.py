import os
import numpy as np
import pandas as pd
import plotly.express as px

# ------------------------------------------------------------
# Create Folder to Save Reports
# ------------------------------------------------------------
folder = "SocialMedia_Dashboard"
if not os.path.exists(folder):
    os.makedirs(folder)

# ------------------------------------------------------------
# Generate Sample Dataset
# ------------------------------------------------------------
np.random.seed(100)
platforms = ["Facebook", "Instagram", "YouTube", "LinkedIn", "Twitter"]
post_types = ["Image", "Video", "Reel", "Story", "Text"]
times = ["Morning", "Afternoon", "Evening", "Night"]
rows = 300

df = pd.DataFrame({
    "Platform": np.random.choice(platforms, rows),
    "Post_Type": np.random.choice(post_types, rows),
    "Posting_Time": np.random.choice(times, rows),
    "Likes": np.random.randint(100, 10000, rows),
    "Comments": np.random.randint(10, 800, rows),
    "Shares": np.random.randint(5, 500, rows),
    "Views": np.random.randint(1000, 50000, rows)
})

# ------------------------------------------------------------
# Calculate Engagement Rate
# ------------------------------------------------------------
df["Engagement"] = (
    df["Likes"] +
    df["Comments"] +
    df["Shares"]
)
df["Engagement_Rate"] = (
    df["Engagement"] / df["Views"] * 100
).round(2)

print("=" * 60)
print("SOCIAL MEDIA DATASET")
print("=" * 60)
print(df.head())

# ============================================================
# 1. Analyse Post Performance
# ============================================================
print("\n========== TOP PERFORMING POSTS ==========\n")
top_posts = df.sort_values(
    by="Engagement_Rate",
    ascending=False
).head(10)
print(top_posts)

# ============================================================
# 2. Compare Engagement Across Platforms
# ============================================================
platform_summary = (
    df.groupby("Platform")["Engagement_Rate"]
    .mean()
    .sort_values(ascending=False)
)
print("\n========== PLATFORM ENGAGEMENT ==========\n")
print(platform_summary)

# ============================================================
# 3. Identify Best Posting Time
# ============================================================
best_time = (
    df.groupby("Posting_Time")["Engagement_Rate"]
    .mean()
    .sort_values(ascending=False)
)
print("\n========== BEST POSTING TIME ==========\n")
print(best_time)

# ============================================================
# 4. Interactive Dashboard (Plotly)
# ============================================================

# Chart 1 - Platform Engagement
fig1 = px.bar(
    platform_summary,
    title="Average Engagement Rate by Platform",
    labels={"value": "Engagement Rate (%)"},
    color=platform_summary.values
)
fig1.show()
fig1.write_html(folder + "/Platform_Engagement.html")

# ------------------------------------------------------------
# Chart 2 - Posting Time
# ------------------------------------------------------------
fig2 = px.bar(
    best_time,
    title="Best Posting Time",
    color=best_time.values
)
fig2.show()
fig2.write_html(folder + "/Best_Posting_Time.html")

# ------------------------------------------------------------
# Chart 3 - Post Type Distribution
# ------------------------------------------------------------
fig3 = px.pie(
    df,
    names="Post_Type",
    title="Post Type Distribution"
)
fig3.show()
fig3.write_html(folder + "/Post_Type.html")

# ------------------------------------------------------------
# Chart 4 - Engagement Scatter Plot
# ------------------------------------------------------------
fig4 = px.scatter(
    df,
    x="Views",
    y="Engagement_Rate",
    color="Platform",
    size="Likes",
    title="Views vs Engagement Rate"
)
fig4.show()
fig4.write_html(folder + "/Scatter.html")

# ------------------------------------------------------------
# Chart 5 - Box Plot
# ------------------------------------------------------------
fig5 = px.box(
    df,
    x="Platform",
    y="Engagement_Rate",
    color="Platform",
    title="Platform-wise Engagement Distribution"
)
fig5.show()
fig5.write_html(folder + "/BoxPlot.html")

# ------------------------------------------------------------
# Chart 6 - Histogram
# ------------------------------------------------------------
fig6 = px.histogram(
    df,
    x="Engagement_Rate",
    color="Platform",
    title="Engagement Rate Distribution"
)
fig6.show()
fig6.write_html(folder + "/Histogram.html")

# ============================================================
# 5. Automated Marketing Insights
# ============================================================
print("\n================ AUTOMATED MARKETING INSIGHTS ================\n")
best_platform = platform_summary.idxmax()
highest_rate = platform_summary.max()
print("Best Performing Platform :", best_platform)
print("Average Engagement Rate :", round(highest_rate, 2), "%")

best_posting_time = best_time.idxmax()
print("\nBest Posting Time :", best_posting_time)

best_post_type = (
    df.groupby("Post_Type")["Engagement_Rate"]
    .mean()
    .idxmax()
)
print("\nBest Post Type :", best_post_type)

highest_post = top_posts.iloc[0]
print("\nHighest Performing Post")
print(highest_post)

# ============================================================
# 6. Export Dashboard Reports
# ============================================================
summary = pd.DataFrame({
    "Platform": platform_summary.index,
    "Average_Engagement_Rate": platform_summary.values
})
summary.to_csv(
    folder + "/Engagement_Report.csv",
    index=False
)
print("\nDashboard reports exported successfully.")

# ============================================================
# Analytical Observations
# ============================================================
print("\n================ ANALYTICAL OBSERVATIONS ================\n")
print("1. Engagement Rate measures audience interaction.")
print("2. Platform comparison identifies the best social media platform.")
print("3. Posting time analysis reveals the optimal publishing schedule.")
print("4. Interactive Plotly charts allow dynamic data exploration.")
print("5. Scatter plots show the relationship between views and engagement.")
print("6. Box plots identify variations in engagement across platforms.")
print("7. Histograms visualize engagement distribution.")
print("8. Marketing insights help improve campaign performance.")
print("9. Dashboard reports are exported as HTML files.")
print("10. CSV summary report is generated for further analysis.")
print("\nAll dashboard reports are saved in the folder:")
print(folder)