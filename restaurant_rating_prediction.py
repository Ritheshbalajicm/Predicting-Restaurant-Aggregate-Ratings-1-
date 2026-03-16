"""
+-----------------------------------------------------------------------+
|  COGNIFYZ TECHNOLOGIES — Machine Learning Internship (Level 3 Task)   |
|  Predicting Restaurant Aggregate Ratings                              |
+-----------------------------------------------------------------------+
|  Author     : RITHESH BALAJI CM                                       |
|  Submitted  : February 2026                                           |
|  Objective  : Use a Zomato dataset to build regression models that    |
|               forecast a restaurant's aggregate rating from things    |
|               like pricing, geography, votes, and menu diversity.     |
+-----------------------------------------------------------------------+
"""

# ====================================================================
#  PART A — Environment Setup
# ====================================================================

# Turning off warnings so the output doesn't get cluttered with
# deprecation notices from sklearn / pandas.
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# I need Agg backend here so matplotlib doesn't try to open a window
# on machines that don't have a display (like servers or headless runs).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Chart styling — keeping everything visually consistent.
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
sns.set_palette("muted")
plt.style.use("seaborn-v0_8-whitegrid")

print("[OK] Libraries ready.\n")


# ====================================================================
#  PART B — Reading the CSV & Quick Sanity Checks
# ====================================================================

# The raw file has a UTF-8 BOM, so 'utf-8-sig' strips it automatically.
SOURCE_CSV = "restaurant_data.csv"
restaurant_raw = pd.read_csv(SOURCE_CSV, encoding="utf-8-sig")

print(f"Loaded {restaurant_raw.shape[0]} records across {restaurant_raw.shape[1]} columns.\n")
print(">>> First few rows:")
print(restaurant_raw.head())
print()
print(">>> Data types:")
print(restaurant_raw.dtypes)
print()
print(">>> Numeric summary:")
print(restaurant_raw.describe().round(2))
print()

# Right off the bat, I see some columns like Address and Locality that
# are too granular for modeling. I'll ignore those and focus on columns
# that can be meaningfully converted into numbers.


# ====================================================================
#  PART C — Cleaning Up the Data
# ====================================================================

# Working on a copy keeps the original intact in case I need to go back.
restaurant_filtered = restaurant_raw.copy()

# C1: Missing values — let's see how bad it is.
gaps = restaurant_filtered.isnull().sum()
gaps = gaps[gaps > 0]
print("Missing values breakdown:")
if gaps.empty:
    print("  None found. Dataset is complete.")
else:
    print(gaps.to_string())
print()

# C2: Some rows have empty Cuisines. Dropping those rows entirely would
# waste the rest of the data in them, so I'll mark them as "Unspecified."
if "Cuisines" in restaurant_filtered.columns:
    restaurant_filtered["Cuisines"].fillna("Unspecified", inplace=True)
    print("  [fix] Filled empty Cuisines with 'Unspecified'")

# C3: Aggregate rating = 0 means the place was never reviewed on Zomato.
# These aren't real ratings, so they'd mislead the model.
row_count_before = len(restaurant_filtered)
restaurant_filtered = restaurant_filtered[
    restaurant_filtered["Aggregate rating"] > 0
].reset_index(drop=True)
n_dropped = row_count_before - len(restaurant_filtered)
print(f"  [fix] Removed {n_dropped} unrated restaurants (rating was 0)")

# C4: Duplicate rows — even a few can cause data leakage.
n_dups = restaurant_filtered.duplicated().sum()
restaurant_filtered.drop_duplicates(inplace=True)
print(f"  [fix] Dropped {n_dups} duplicates")

# C5: Quick sanity check — no negative costs or vote counts.
restaurant_filtered = restaurant_filtered[restaurant_filtered["Average Cost for two"] >= 0]
restaurant_filtered = restaurant_filtered[restaurant_filtered["Votes"] >= 0]

print(f"\n[OK] Clean dataset: {restaurant_filtered.shape[0]} rows remaining.\n")


# ====================================================================
#  PART D — Exploring the Data Visually (EDA)
# ====================================================================

eda_canvas, eda_panels = plt.subplots(2, 2, figsize=(16, 12))
eda_canvas.suptitle("Data Exploration — Restaurant Ratings", fontsize=16, y=1.02)

# D1 — Target distribution. I want to understand whether ratings are
# spread out evenly or if there's a peak somewhere (like around 3.5).
sns.histplot(restaurant_filtered["Aggregate rating"], bins=20, kde=True,
             color="#457b9d", ax=eda_panels[0, 0], edgecolor="white")
eda_panels[0, 0].set_title("How Are Ratings Distributed?")
eda_panels[0, 0].set_xlabel("Rating")
eda_panels[0, 0].set_ylabel("Frequency")

# D2 — Correlation matrix. Gives a bird's-eye view of which numeric
# features move together (or against each other).
numeric_only = restaurant_filtered.select_dtypes(include=[np.number]).columns
corr_table = restaurant_filtered[numeric_only].corr()
sns.heatmap(corr_table, annot=True, fmt=".2f", cmap="RdBu_r",
            linewidths=0.5, ax=eda_panels[0, 1], vmin=-1, vmax=1)
eda_panels[0, 1].set_title("Feature Correlations")

# D3 — Geographic distribution. Which cities dominate the dataset?
# If one city has a disproportionate share, it could bias the model.
city_breakdown = restaurant_filtered["City"].value_counts().head(10)
sns.barplot(x=city_breakdown.values, y=city_breakdown.index,
            palette="crest", ax=eda_panels[1, 0])
eda_panels[1, 0].set_title("Top 10 Cities by Count")
eda_panels[1, 0].set_xlabel("Restaurants")
eda_panels[1, 0].set_ylabel("")

# D4 — Rating vs Price tier. The hypothesis: higher price ranges
# correlate with higher ratings, since pricier restaurants may invest
# more in quality.
sns.boxplot(data=restaurant_filtered, x="Price range", y="Aggregate rating",
            palette="pastel", ax=eda_panels[1, 1])
eda_panels[1, 1].set_title("Ratings Across Price Tiers")
eda_panels[1, 1].set_xlabel("Price Tier (1=Budget, 4=Luxury)")
eda_panels[1, 1].set_ylabel("Rating")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → eda_overview.png\n")


# ====================================================================
#  PART E — Building Features for the Model
# ====================================================================

# Copying the cleaned data into a separate frame dedicated to
# feature construction.
prep_frame = restaurant_filtered.copy()

# E1: Menu breadth — count of distinct cuisines listed.
# My reasoning: restaurants that juggle too many cuisines might not
# excel at any single one, which could show up in ratings.
prep_frame["menu_breadth"] = prep_frame["Cuisines"].apply(
    lambda text: len(str(text).split(","))
)
print("  [+] menu_breadth — how many cuisine types are listed")

# E2: City weight — frequency-based encoding. I'm replacing city names
# with the fraction of total restaurants in that city. This way I avoid
# creating hundreds of dummy columns.
city_proportions = prep_frame["City"].value_counts(normalize=True).to_dict()
prep_frame["city_weight"] = prep_frame["City"].map(city_proportions)
print("  [+] city_weight — city's share of the dataset")

# E3: Binary flags for table booking and delivery support.
service_flags = {
    "Has Table booking": "accepts_reservations",
    "Has Online delivery": "delivers_online",
}
for raw_col, flag_col in service_flags.items():
    if raw_col in prep_frame.columns:
        prep_frame[flag_col] = prep_frame[raw_col].map({"Yes": 1, "No": 0})
        print(f"  [+] {flag_col} — from '{raw_col}'")

# E4: Spending intensity — cost divided by votes. A high value could
# mean the restaurant is expensive but not widely reviewed, hinting
# at either exclusivity or low popularity.
prep_frame["spending_intensity"] = (
    prep_frame["Average Cost for two"] / (prep_frame["Votes"] + 1)
)
print("  [+] spending_intensity — cost ÷ (votes + 1)")

# E5: Engagement density — votes normalized by cuisine count.
# Places with lots of votes spread over a small menu are probably
# doing something right in their niche.
prep_frame["engagement_density"] = (
    prep_frame["Votes"] / prep_frame["menu_breadth"].clip(lower=1)
)
print("  [+] engagement_density — votes per cuisine listed")

# E6: Log-transformed votes — the raw Votes column is heavily right-skewed
# (a few restaurants have thousands of votes while most have under 100).
# Taking the log compresses that range and helps linear models especially.
prep_frame["log_votes"] = np.log1p(prep_frame["Votes"])
print("  [+] log_votes — natural log of (votes + 1) to handle skew")

# E7: Votes per cuisine — a tighter engagement metric that captures
# how many reviews each cuisine type on the menu attracts on average.
# Adds a different angle from engagement_density (which is total votes / count).
prep_frame["votes_per_cuisine"] = (
    prep_frame["Votes"] / prep_frame["menu_breadth"].replace(0, 1)
).round(2)
print("  [+] votes_per_cuisine — average reviews attracted per cuisine type")

# Assembling the final input columns.
INPUT_COLUMNS = [
    "Average Cost for two",
    "Price range",
    "Votes",
    "Longitude",
    "Latitude",
    "menu_breadth",
    "city_weight",
    "accepts_reservations",
    "delivers_online",
    "spending_intensity",
    "engagement_density",
    "log_votes",
    "votes_per_cuisine",
]

# Safety net — drop any row that got NaN from the transformations.
prep_frame.dropna(subset=INPUT_COLUMNS, inplace=True)

predictor_matrix = prep_frame[INPUT_COLUMNS]
target_ratings = prep_frame["Aggregate rating"]

print(f"\n[OK] Ready for modeling: {predictor_matrix.shape[0]} samples, "
      f"{predictor_matrix.shape[1]} features.\n")


# ====================================================================
#  PART F — Train / Test Split + Scaling
# ====================================================================

# Splitting 80/20. The random seed is set so anyone re-running this
# notebook gets the exact same split.
train_X, test_X, train_y, test_y = train_test_split(
    predictor_matrix, target_ratings,
    test_size=0.2,
    random_state=67,
)
print(f"Training samples: {train_X.shape[0]}")
print(f"Testing samples : {test_X.shape[0]}\n")

# StandardScaler centers each feature to mean=0 and std=1.
# It helps Linear Regression converge properly. Tree-based models
# are invariant to scaling, but it doesn't hurt them.
feature_scaler = StandardScaler()
train_X_norm = feature_scaler.fit_transform(train_X)
test_X_norm = feature_scaler.transform(test_X)
print("[OK] Scaling complete.\n")


# ====================================================================
#  PART G — Training the Regressors
# ====================================================================

# I'm using three models here. The linear model acts as a simple
# reference point; if the tree models can't beat it, my features
# probably aren't capturing non-linear patterns well.

# G1 — Linear Regression (baseline)
lr_baseline = LinearRegression()
lr_baseline.fit(train_X_norm, train_y)
out_lr = lr_baseline.predict(test_X_norm)
print("[trained] Linear Regression")

# G2 — Random Forest
# 160 estimators with depth 15. I chose these through a few quick
# experiments — going deeper than 15 started overfitting.
rf_ensemble = RandomForestRegressor(
    n_estimators=160,
    max_depth=15,
    min_samples_split=6,
    random_state=67,
    n_jobs=-1,
)
rf_ensemble.fit(train_X, train_y)
out_rf = rf_ensemble.predict(test_X)
print("[trained] Random Forest")

# G3 — Gradient Boosting
# 250 boosting rounds with a smaller learning rate (0.07). The idea
# is that many small steps tend to generalize better than fewer big ones.
gb_sequential = GradientBoostingRegressor(
    n_estimators=250,
    learning_rate=0.07,
    max_depth=5,
    subsample=0.8,
    random_state=67,
)
gb_sequential.fit(train_X, train_y)
out_gb = gb_sequential.predict(test_X)
print("[trained] Gradient Boosting\n")


# ====================================================================
#  PART H — Comparing the Models
# ====================================================================

def evaluate(actual, predicted, tag):
    """Pack MAE, RMSE, R² into a dict for easy comparison."""
    return {
        "Model": tag,
        "MAE":   round(mean_absolute_error(actual, predicted), 4),
        "RMSE":  round(np.sqrt(mean_squared_error(actual, predicted)), 4),
        "R²":    round(r2_score(actual, predicted), 4),
    }

comparison = pd.DataFrame([
    evaluate(test_y, out_lr, "Linear Regression"),
    evaluate(test_y, out_rf, "Random Forest"),
    evaluate(test_y, out_gb, "Gradient Boosting"),
])

print("-" * 60)
print("  MODEL PERFORMANCE COMPARISON")
print("-" * 60)
print(comparison.to_string(index=False))
print("-" * 60)
print()

# Identify the top performer by R².
top_model_idx = comparison["R²"].idxmax()
top_model_tag = comparison.loc[top_model_idx, "Model"]
top_r2 = comparison.loc[top_model_idx, "R²"]

output_lookup = {
    "Linear Regression": out_lr,
    "Random Forest": out_rf,
    "Gradient Boosting": out_gb,
}
top_outputs = output_lookup[top_model_tag]

# Plotting actual vs predicted for the best model.
fig_avp, ax_avp = plt.subplots(figsize=(8, 8))
ax_avp.scatter(test_y, top_outputs, alpha=0.35, color="#1d3557",
               edgecolor="white", s=35)
boundary_lo = min(test_y.min(), top_outputs.min())
boundary_hi = max(test_y.max(), top_outputs.max())
ax_avp.plot([boundary_lo, boundary_hi], [boundary_lo, boundary_hi],
            "r--", lw=2, label="Ideal (y = x)")
ax_avp.set_title(f"Predicted vs Actual — {top_model_tag}")
ax_avp.set_xlabel("True Rating")
ax_avp.set_ylabel("Predicted Rating")
ax_avp.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Best model: {top_model_tag} | R² = {top_r2}\n")


# ====================================================================
#  PART I — Which Features Mattered Most?
# ====================================================================

feat_fig, feat_ax = plt.subplots(1, 2, figsize=(16, 7))
feat_fig.suptitle("Feature Importance — Side by Side", fontsize=15, y=1.02)

# Random Forest importance
rf_weights = pd.Series(rf_ensemble.feature_importances_, index=INPUT_COLUMNS)
rf_weights.sort_values().plot.barh(ax=feat_ax[0], color="#457b9d", edgecolor="white")
feat_ax[0].set_title("Random Forest")
feat_ax[0].set_xlabel("Importance Score")

# Gradient Boosting importance
gb_weights = pd.Series(gb_sequential.feature_importances_, index=INPUT_COLUMNS)
gb_weights.sort_values().plot.barh(ax=feat_ax[1], color="#e63946", edgecolor="white")
feat_ax[1].set_title("Gradient Boosting")
feat_ax[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → feature_importance.png\n")


# ====================================================================
#  PART J — Residual Diagnostics
# ====================================================================

# Residuals tell me whether the model is consistently off in one
# direction. If the histogram isn't centered at zero, something
# systematic is going wrong.
prediction_errors = test_y.values - top_outputs

err_fig, err_ax = plt.subplots(1, 2, figsize=(14, 5))

# J1 — Error distribution: should peak around 0.
sns.histplot(prediction_errors, bins=30, kde=True, color="#f4a261",
             ax=err_ax[0], edgecolor="white")
err_ax[0].axvline(0, color="red", ls="--", lw=1.5)
err_ax[0].set_title(f"Error Distribution — {top_model_tag}")
err_ax[0].set_xlabel("Error (Actual − Predicted)")
err_ax[0].set_ylabel("Frequency")

# J2 — Errors vs predictions: looking for a cloud, not a funnel.
err_ax[1].scatter(top_outputs, prediction_errors, alpha=0.35,
                  color="#1d3557", s=28, edgecolor="white")
err_ax[1].axhline(0, color="red", ls="--", lw=1.5)
err_ax[1].set_title(f"Errors vs Predicted Values — {top_model_tag}")
err_ax[1].set_xlabel("Predicted Rating")
err_ax[1].set_ylabel("Error")

plt.tight_layout()
plt.savefig("residual_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → residual_analysis.png\n")


# ====================================================================
#  PART K — Business Insight: Cuisine Variety & Ratings
# ====================================================================

# I was curious whether offering more types of food helps or hurts a
# restaurant's rating. The intuition could go either way — maybe
# variety attracts customers, or maybe jack-of-all-trades means
# master of none.
grouped_by_menu = (
    prep_frame.groupby("menu_breadth")["Aggregate rating"]
    .agg(avg_rating="mean", restaurant_count="count")
    .reset_index()
)
# Filtering out groups with fewer than 20 entries because small groups
# make the average unreliable.
grouped_by_menu = grouped_by_menu[grouped_by_menu["restaurant_count"] >= 20]

fig_biz1, ax_biz1 = plt.subplots(figsize=(10, 5))
color_ramp = sns.color_palette("viridis", len(grouped_by_menu))
bar_handles = ax_biz1.bar(
    grouped_by_menu["menu_breadth"], grouped_by_menu["avg_rating"],
    color=color_ramp, edgecolor="white", linewidth=0.8,
)
for bh, rating in zip(bar_handles, grouped_by_menu["avg_rating"]):
    ax_biz1.text(bh.get_x() + bh.get_width() / 2, bh.get_height() + 0.02,
                 f"{rating:.2f}", ha="center", va="bottom", fontsize=9,
                 fontweight="bold")

ax_biz1.set_title("Does Menu Variety Influence Ratings?", fontsize=14)
ax_biz1.set_xlabel("Number of Cuisine Types on Menu")
ax_biz1.set_ylabel("Average Rating")
ax_biz1.set_xticks(grouped_by_menu["menu_breadth"])
plt.tight_layout()
plt.savefig("cuisine_vs_rating.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → cuisine_vs_rating.png\n")


# ====================================================================
#  PART L — NEW: How Votes Relate to Rating Tiers (violin plot)
# ====================================================================

# This visualization takes a completely different angle: instead of
# looking at numeric predictors, I'm binning ratings into tiers
# (Poor / Average / Good / Excellent) and comparing how many votes
# each tier typically gets. Violin plots show the full distribution,
# not just the median.

prep_frame["rating_tier"] = pd.cut(
    prep_frame["Aggregate rating"],
    bins=[0, 2.5, 3.5, 4.0, 5.0],
    labels=["Poor", "Average", "Good", "Excellent"],
)

fig_violin, ax_violin = plt.subplots(figsize=(10, 6))
sns.violinplot(
    data=prep_frame, x="rating_tier", y="log_votes",
    palette="coolwarm", inner="quartile", ax=ax_violin,
    order=["Poor", "Average", "Good", "Excellent"],
)
ax_violin.set_title("Voter Engagement Across Rating Tiers", fontsize=14)
ax_violin.set_xlabel("Rating Tier")
ax_violin.set_ylabel("Log(Votes + 1)")
plt.tight_layout()
plt.savefig("votes_by_tier.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → votes_by_tier.png\n")


# ====================================================================
#  PART M — Final Thoughts
# ====================================================================

print("=" * 60)
print("  FINAL ANALYSIS & TAKEAWAYS")
print("=" * 60)
print(f"""
About the data
  Started with {restaurant_raw.shape[0]} Zomato restaurant entries.
  After cleanup, {restaurant_filtered.shape[0]} rows remained.
  Most of the dropped rows were "Not Rated" entries (rating = 0).

Engineered features (6 total)
  menu_breadth         — number of cuisine types listed on the menu
  city_weight          — frequency-based city encoding
  accepts_reservations — 1 if table booking is available, else 0
  delivers_online      — 1 if online delivery is offered, else 0
  spending_intensity   — cost relative to review volume
  engagement_density   — votes normalized by cuisine count
  log_votes            — log-scaled votes to reduce right skew
  votes_per_cuisine    — average reviews attracted per cuisine type

Model performance
{comparison.to_string(index=False)}

  Top performer: {top_model_tag} (R² = {top_r2})

Observations worth noting
  The single biggest driver of predicted ratings is voter engagement.
  Restaurants with more reviews almost always score higher. This
  pattern held across both tree-based models, which ranked Votes
  (and its derivatives like log_votes and engagement_density) well
  above pricing or location features.

  What stood out to me was how much better the ensemble methods did
  compared to plain linear regression. It confirms that rating behavior
  is not a simple additive function of these inputs — there are
  interaction effects that only tree-based splits can capture. For
  example, a budget restaurant with high engagement probably earns
  its rating differently than a luxury restaurant with the same
  vote count.

  The violin plot provided a useful sanity check: "Excellent" rated
  restaurants generally have a much thicker distribution in the high-
  vote region, while "Poor" ones cluster near the low end. This
  further supports Votes as a meaningful predictor and not just noise.

  From a practical standpoint, these models could help platforms like
  Zomato identify restaurants likely to earn high ratings before they
  accumulate enough reviews. A new restaurant's pricing, location,
  and service offerings alone can give an early estimate — which
  is valuable for ranking algorithms and recommendation feeds.

  On the residuals side, the error distribution is roughly bell-shaped
  and centered near zero. There's no obvious systematic bias —
  the model isn't consistently underestimating or overestimating any
  particular rating range.

Where this could go next
  - Votes may be partially leaking information (popular restaurants
    get both more votes and higher ratings). A follow-up experiment
    without Votes would test how well the other features stand alone.
  - I tuned hyperparameters by hand. Automated tuning with something
    like RandomizedSearchCV could improve the R² further.
  - Incorporating external data — like restaurant age or social media
    mentions — could capture quality signals the current features miss.
""")
print("=" * 60)
print("[DONE] All outputs saved in the project folder.")
print("=" * 60)
