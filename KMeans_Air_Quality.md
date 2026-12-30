Air Quality Analysis with K-Means Clustering
================
Gizem Oz

## Project Overview

This analysis explores air pollution profiles using K-Means clustering
on the [Air Quality and Pollution Assessment
dataset](https://www.kaggle.com/datasets/mujtabamatin/air-quality-and-pollution-assessment).

To reproduce the analysis, place the CSV file at `data/air_quality.csv`
relative to this R Markdown file and install the `rmarkdown`, `knitr`,
`caret`, and `e1071` packages. The reported results refer to the
original dataset and the seed used below.

# 1. Data Understanding and Preprocessing

## 1.1. Data Loading

``` r
# Load the CSV file and inspect the first six observations.
df <- read.csv("data/air_quality.csv")
head(df)
```

    ##   Temperature Humidity PM2.5 PM10  NO2  SO2   CO Proximity_to_Industrial_Areas
    ## 1        29.8     59.1   5.2 17.9 18.9  9.2 1.72                           6.3
    ## 2        28.3     75.6   2.3 12.2 30.8  9.7 1.64                           6.0
    ## 3        23.1     74.7  26.7 33.8 24.4 12.6 1.63                           5.2
    ## 4        27.1     39.1   6.1  6.3 13.5  5.3 1.15                          11.1
    ## 5        26.5     70.7   6.9 16.0 21.9  5.6 1.01                          12.7
    ## 6        39.4     96.6  14.6 35.5 42.9 17.9 1.82                           3.1
    ##   Population_Density Air.Quality
    ## 1                319    Moderate
    ## 2                611    Moderate
    ## 3                619    Moderate
    ## 4                551        Good
    ## 5                303        Good
    ## 6                674   Hazardous

## 1.2. Dataset Structure

``` r
# Check the number of rows and columns.
dim(df)
```

    ## [1] 5000   10

``` r
# Inspect column names.
names(df)
```

    ##  [1] "Temperature"                   "Humidity"                     
    ##  [3] "PM2.5"                         "PM10"                         
    ##  [5] "NO2"                           "SO2"                          
    ##  [7] "CO"                            "Proximity_to_Industrial_Areas"
    ##  [9] "Population_Density"            "Air.Quality"

``` r
# Inspect variable types and example values.
str(df)
```

    ## 'data.frame':    5000 obs. of  10 variables:
    ##  $ Temperature                  : num  29.8 28.3 23.1 27.1 26.5 39.4 41.7 31 29.4 33.2 ...
    ##  $ Humidity                     : num  59.1 75.6 74.7 39.1 70.7 96.6 82.5 59.6 93.8 80.5 ...
    ##  $ PM2.5                        : num  5.2 2.3 26.7 6.1 6.9 14.6 1.7 5 10.3 11.1 ...
    ##  $ PM10                         : num  17.9 12.2 33.8 6.3 16 35.5 15.8 16.8 22.7 24.4 ...
    ##  $ NO2                          : num  18.9 30.8 24.4 13.5 21.9 42.9 31.1 24.2 45.1 32 ...
    ##  $ SO2                          : num  9.2 9.7 12.6 5.3 5.6 17.9 12.7 13.6 11.8 15.3 ...
    ##  $ CO                           : num  1.72 1.64 1.63 1.15 1.01 1.82 1.8 1.38 2.03 1.69 ...
    ##  $ Proximity_to_Industrial_Areas: num  6.3 6 5.2 11.1 12.7 3.1 4.6 6.3 5.4 4.9 ...
    ##  $ Population_Density           : int  319 611 619 551 303 674 735 443 486 535 ...
    ##  $ Air.Quality                  : chr  "Moderate" "Moderate" "Moderate" "Good" ...

## 1.3. Numerical and Categorical Features

``` r
# Identify the unique air quality labels.
unique(df$Air.Quality)
```

    ## [1] "Moderate"  "Good"      "Hazardous" "Poor"

``` r
# Count observations in each air quality class.
table(df$Air.Quality)
```

    ## 
    ##      Good Hazardous  Moderate      Poor 
    ##      2000       500      1500      1000

``` r
# Convert air quality labels into ordered categories for stratified sampling.
df$Air.Quality <- factor(
  df$Air.Quality,
  levels = c("Good", "Moderate", "Poor", "Hazardous"),
  ordered = TRUE
)
```

``` r
# Inspect the target variable structure.
str(df$Air.Quality)
```

    ##  Ord.factor w/ 4 levels "Good"<"Moderate"<..: 2 2 2 1 1 4 3 2 3 3 ...

``` r
# Inspect the ordered factor levels.
levels(df$Air.Quality)
```

    ## [1] "Good"      "Moderate"  "Poor"      "Hazardous"

``` r
# Count observations by air quality class.
table(df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##      2000      1500      1000       500

``` r
# Identify numerical columns.
sapply(df, is.numeric)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                          TRUE                          TRUE                          TRUE 
    ##                          PM10                           NO2                           SO2 
    ##                          TRUE                          TRUE                          TRUE 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                          TRUE                          TRUE                          TRUE 
    ##                   Air.Quality 
    ##                         FALSE

``` r
# Select numerical columns for statistical analysis.
numeric_df <- df[, sapply(df, is.numeric)]
```

``` r
# Separate categorical columns while preserving the data frame structure.
categorical_df <- df[, sapply(df, is.factor), drop = FALSE]
```

``` r
# Check the dimensions of the numerical and categorical subsets.
dim(numeric_df)
```

    ## [1] 5000    9

``` r
dim(categorical_df)
```

    ## [1] 5000    1

## 1.4. Missing Value Analysis

``` r
# Count missing values in the dataset.
sum(is.na(df))
```

    ## [1] 0

``` r
# Count missing values by column.
colSums(is.na(df))
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                             0                             0                             0 
    ##                          PM10                           NO2                           SO2 
    ##                             0                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                             0                             0                             0 
    ##                   Air.Quality 
    ##                             0

``` r
# Calculate the percentage of missing values in each column.
colSums(is.na(df)) / nrow(df) * 100
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                             0                             0                             0 
    ##                          PM10                           NO2                           SO2 
    ##                             0                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                             0                             0                             0 
    ##                   Air.Quality 
    ##                             0

No missing values were found in any feature. The missing value rate was
0% for all variables, so no imputation or row removal was performed and
all 5,000 observations were retained.

## 1.5. Descriptive Statistics

``` r
# Inspect the center, range, and spread of temperature.
mean(df$Temperature)
```

    ## [1] 30.02902

``` r
min(df$Temperature)
```

    ## [1] 13.4

``` r
max(df$Temperature)
```

    ## [1] 58.6

``` r
sd(df$Temperature)
```

    ## [1] 6.720661

``` r
# Calculate feature means.
sapply(numeric_df, mean)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                     30.029020                     70.056120                     20.142140 
    ##                          PM10                           NO2                           SO2 
    ##                     30.218360                     26.412100                     10.014820 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                      1.500354                      8.425400                    497.423800

``` r
# Calculate the mean, minimum, maximum, and standard deviation of each numerical feature.
descriptive_stats <- data.frame(
  Mean = sapply(numeric_df, mean),
  Min = sapply(numeric_df, min),
  Max = sapply(numeric_df, max),
  SD = sapply(numeric_df, sd)
)
```

``` r
# Display the descriptive statistics.
descriptive_stats
```

    ##                                     Mean    Min    Max          SD
    ## Temperature                    30.029020  13.40  58.60   6.7206614
    ## Humidity                       70.056120  36.00 128.10  15.8635767
    ## PM2.5                          20.142140   0.00 295.00  24.5545459
    ## PM10                           30.218360  -0.20 315.80  27.3491994
    ## NO2                            26.412100   7.40  64.90   8.8953564
    ## SO2                            10.014820  -6.20  44.90   6.7503034
    ## CO                              1.500354   0.65   3.72   0.5460267
    ## Proximity_to_Industrial_Areas   8.425400   2.50  25.80   3.6109437
    ## Population_Density            497.423800 188.00 957.00 152.7540839

``` r
# Round the summary statistics for readability.
round(descriptive_stats, 2)
```

    ##                                 Mean    Min    Max     SD
    ## Temperature                    30.03  13.40  58.60   6.72
    ## Humidity                       70.06  36.00 128.10  15.86
    ## PM2.5                          20.14   0.00 295.00  24.55
    ## PM10                           30.22  -0.20 315.80  27.35
    ## NO2                            26.41   7.40  64.90   8.90
    ## SO2                            10.01  -6.20  44.90   6.75
    ## CO                              1.50   0.65   3.72   0.55
    ## Proximity_to_Industrial_Areas   8.43   2.50  25.80   3.61
    ## Population_Density            497.42 188.00 957.00 152.75

### 1.5.1. Skewness Analysis

``` r
# Load the package used to calculate skewness.
library(e1071)
```

``` r
# Calculate skewness for each numerical feature.
sapply(numeric_df, skewness, type = 1)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                     0.7519611                     0.2804438                     2.8900426 
    ##                          PM10                           NO2                           SO2 
    ##                     2.5340543                     0.6385910                     1.1664222 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                     0.8788040                     0.4696106                     0.2041698

``` r
# Calculate moment-based skewness and add it to the summary table.
descriptive_stats$Skewness <- sapply(
  numeric_df, skewness, type = 1
)

round(descriptive_stats, 2)
```

    ##                                 Mean    Min    Max     SD Skewness
    ## Temperature                    30.03  13.40  58.60   6.72     0.75
    ## Humidity                       70.06  36.00 128.10  15.86     0.28
    ## PM2.5                          20.14   0.00 295.00  24.55     2.89
    ## PM10                           30.22  -0.20 315.80  27.35     2.53
    ## NO2                            26.41   7.40  64.90   8.90     0.64
    ## SO2                            10.01  -6.20  44.90   6.75     1.17
    ## CO                              1.50   0.65   3.72   0.55     0.88
    ## Proximity_to_Industrial_Areas   8.43   2.50  25.80   3.61     0.47
    ## Population_Density            497.42 188.00 957.00 152.75     0.20

All numerical features exhibited positive skewness. PM2.5 (2.89), PM10
(2.53), and SO2 (1.17) were strongly right-skewed. Temperature, NO2, and
CO showed moderate skewness, while Humidity,
Proximity_to_Industrial_Areas, and Population_Density were approximately
symmetric.

## 1.6. Data Visualization

### 1.6.1. Histograms

``` r
# Plot histograms of the nine numerical features in a 3 x 3 layout.
par(mfrow = c(3, 3))

for (variable in names(numeric_df)) {
  hist(
    numeric_df[[variable]],
    main = variable,
    xlab = variable,
    ylab = "Frequency",
    col = "skyblue",
    border = "white",
    breaks = 30
  )
}
```

![](KMeans_Air_Quality_files/figure-gfm/unnamed-chunk-26-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The histograms show pronounced right skewness for PM2.5, PM10, and SO2,
consistent with the calculated skewness coefficients. Humidity and
Population_Density have relatively symmetric distributions. CO and
Proximity_to_Industrial_Areas exhibit multiple peaks, suggesting
possible subgroups for clustering.

### 1.6.2. Boxplots

``` r
# Plot boxplots to inspect medians, quartiles, and potential outliers.
par(mfrow = c(3, 3))

for (variable in names(numeric_df)) {
  boxplot(
    numeric_df[[variable]],
    main = variable,
    ylab = variable,
    col = "skyblue",
    border = "steelblue",
    outcol = "red",
    outpch = 19
  )
}
```

![](KMeans_Air_Quality_files/figure-gfm/unnamed-chunk-27-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The boxplots reveal many potential upper-tail outliers, particularly for
PM2.5, PM10, and SO2. High pollutant concentrations may contain
important information, so statistical outliers were not automatically
removed. The clustering model uses the original numerical measurements
after standardization, without log transformations.

## 1.7. Train-Test Split

``` r
# Load the package used for stratified sampling.
library(caret)

# Set a random seed for reproducible sampling.
set.seed(42)
```

``` r
# Select training indices using stratified sampling to preserve class proportions.
train_index <- createDataPartition(
  df$Air.Quality,
  p = 0.8,
  list = FALSE
)
```

``` r
# Inspect the selected training indices.
head(train_index)
```

    ##      Resample1
    ## [1,]         1
    ## [2,]         2
    ## [3,]         3
    ## [4,]         4
    ## [5,]         5
    ## [6,]         6

``` r
length(train_index)
```

    ## [1] 4000

``` r
# Use the selected indices for training and the remaining indices for testing.
train_df <- df[train_index, ]

test_df <- df[-train_index, ]
```

``` r
# Check the dimensions of the training and test subsets.
dim(train_df)
```

    ## [1] 4000   10

``` r
dim(test_df)
```

    ## [1] 1000   10

``` r
# Check class counts in both subsets.
table(train_df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##      1600      1200       800       400

``` r
table(test_df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##       400       300       200       100

``` r
# Compare class proportions to verify the stratified split.
prop.table(table(train_df$Air.Quality)) * 100
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##        40        30        20        10

``` r
prop.table(table(test_df$Air.Quality)) * 100
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##        40        30        20        10

The dataset was split into 80% training (4,000 observations) and 20%
testing (1,000 observations) using stratified sampling. Both subsets
preserve the original class proportions (40% Good, 30% Moderate, 20%
Poor, and 10% Hazardous). The labels were used only for the split, not
as clustering features. The test set was not used to fit or evaluate the
clustering model.

## 1.8. Standardization

``` r
# Select numerical features for standardization.
train_numeric <- train_df[, sapply(train_df, is.numeric)]

test_numeric <- test_df[, sapply(test_df, is.numeric)]
```

``` r
# Apply Z-score standardization to the training features.
train_scaled <- scale(train_numeric)
```

``` r
# Check that standardized training feature means are approximately zero.
round(colMeans(train_scaled), 4)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                             0                             0                             0 
    ##                          PM10                           NO2                           SO2 
    ##                             0                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                             0                             0                             0

``` r
# Check that standardized training feature standard deviations equal one.
round(apply(train_scaled, 2, sd), 4)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                             1                             1                             1 
    ##                          PM10                           NO2                           SO2 
    ##                             1                             1                             1 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                             1                             1                             1

``` r
# Extract the training means used for standardization.
train_center <- attr(train_scaled, "scaled:center")

train_center
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                     30.007725                     69.956550                     19.706250 
    ##                          PM10                           NO2                           SO2 
    ##                     29.845950                     26.393975                     10.008150 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                      1.498822                      8.405150                    497.368750

``` r
# Store the standard deviations calculated from the training data.
train_sd <- attr(train_scaled, "scaled:scale")

train_sd
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                     6.7159596                    15.9253415                    23.8727014 
    ##                          PM10                           NO2                           SO2 
    ##                    26.6508472                     8.9095217                     6.7069974 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                     0.5410464                     3.6043642                   152.0191262

``` r
# Scale the test data using training parameters to avoid data leakage.
test_scaled <- scale(
  test_numeric,
  center = train_center,
  scale = train_sd
)
```

``` r
# Inspect test means and standard deviations; they need not equal zero and one.
round(colMeans(test_scaled), 4)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                        0.0159                        0.0313                        0.0913 
    ##                          PM10                           NO2                           SO2 
    ##                        0.0699                        0.0102                        0.0050 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                        0.0142                        0.0281                        0.0018

``` r
round(apply(test_scaled, 2, sd), 4)
```

    ##                   Temperature                      Humidity                         PM2.5 
    ##                        1.0039                        0.9806                        1.1332 
    ##                          PM10                           NO2                           SO2 
    ##                        1.1237                        0.9925                        1.0324 
    ##                            CO Proximity_to_Industrial_Areas            Population_Density 
    ##                        1.0457                        1.0093                        1.0245

``` r
# Check the standardized data dimensions.
dim(train_scaled)
```

    ## [1] 4000    9

``` r
dim(test_scaled)
```

    ## [1] 1000    9

Z-score standardization reduces the effect of different feature scales
on distance-based algorithms. Means and standard deviations were
estimated from the training data only and reused for the test data. The
standardized training features have means approximately zero and
standard deviations equal to one.

# 2. K-Means Clustering

## 2.1. Clustering Data Preparation

``` r
# Check the dimensions of the standardized clustering data.
dim(train_scaled)
```

    ## [1] 4000    9

``` r
# Inspect the numerical features included in clustering.
colnames(train_scaled)
```

    ## [1] "Temperature"                   "Humidity"                     
    ## [3] "PM2.5"                         "PM10"                         
    ## [5] "NO2"                           "SO2"                          
    ## [7] "CO"                            "Proximity_to_Industrial_Areas"
    ## [9] "Population_Density"

``` r
# Check for missing or non-finite values in the clustering data.
sum(!is.finite(train_scaled))
```

    ## [1] 0

## 2.2. Selecting K with the Elbow Method

``` r
# Set a random seed for reproducibility.
set.seed(42)

# Initialize a vector to store WCSS for different cluster counts.
wcss <- numeric(10)
```

``` r
# Fit K-Means for K = 1 through 10 and record total within-cluster sum of squares.

for (k in 1:10) {
  kmeans_result <- kmeans(
    train_scaled,
    centers = k,
    nstart = 25,
    iter.max = 100
  )

  wcss[k] <- kmeans_result$tot.withinss
}
```

``` r
# Display the WCSS values for each cluster count.
data.frame(
  K = 1:10,
  WCSS = round(wcss, 2)
)
```

    ##     K     WCSS
    ## 1   1 35991.00
    ## 2   2 21949.49
    ## 3   3 17911.60
    ## 4   4 15413.74
    ## 5   5 14432.25
    ## 6   6 13724.43
    ## 7   7 13033.98
    ## 8   8 12539.74
    ## 9   9 12109.36
    ## 10 10 11721.13

``` r
# Visualize WCSS across different cluster counts using an elbow plot.

plot(
  1:10,
  wcss,
  type = "b",
  pch = 19,
  col = "steelblue",
  lwd = 2,
  main = "Elbow Method for Optimal K",
  xlab = "Number of Clusters (K)",
  ylab = "Within-Cluster Sum of Squares",
  xaxt = "n"
)

axis(1, at = 1:10)
grid()
```

![](KMeans_Air_Quality_files/figure-gfm/unnamed-chunk-50-1.png)<!-- -->
Within-cluster sum of squares (WCSS) was calculated for K values from 1
to 10. The decrease in WCSS slowed noticeably after K = 4. Four clusters
were selected as a reasonable balance between within-cluster homogeneity
and model complexity; the elbow is a heuristic rather than proof of a
unique optimum.

## 2.3. Fitting the K-Means Model

``` r
# Fit the K-Means model using the selected number of clusters.
set.seed(42)

kmeans_model <- kmeans(
  train_scaled,
  centers = 4,
  nstart = 25,
  iter.max = 100
)
```

``` r
# Display a compact model summary without printing all cluster assignments.
list(
  cluster_sizes = kmeans_model$size,
  total_ss = kmeans_model$totss,
  within_ss = kmeans_model$withinss,
  total_within_ss = kmeans_model$tot.withinss,
  between_ss = kmeans_model$betweenss,
  between_ss_ratio = kmeans_model$betweenss / kmeans_model$totss,
  iterations = kmeans_model$iter,
  ifault = kmeans_model$ifault
)
```

    ## $cluster_sizes
    ## [1]  736 1328 1652  284
    ## 
    ## $total_ss
    ## [1] 35991
    ## 
    ## $within_ss
    ## [1] 4040.323 4779.565 3996.713 2597.140
    ## 
    ## $total_within_ss
    ## [1] 15413.74
    ## 
    ## $between_ss
    ## [1] 20577.26
    ## 
    ## $between_ss_ratio
    ## [1] 0.5717335
    ## 
    ## $iterations
    ## [1] 3
    ## 
    ## $ifault
    ## [1] 0

## 2.4. Examining Cluster Centers

``` r
# Display cluster centers in standardized feature space.

round(kmeans_model$centers, 3)
```

    ##   Temperature Humidity  PM2.5   PM10    NO2    SO2     CO Proximity_to_Industrial_Areas
    ## 1       1.185    1.003  0.058  0.323  1.195  1.235  1.340                        -0.982
    ## 2       0.069    0.083 -0.114 -0.071  0.107  0.063  0.148                        -0.508
    ## 3      -0.732   -0.638 -0.406 -0.548 -0.771 -0.725 -0.895                         0.983
    ## 4       0.858    0.723  2.745  2.684  0.887  0.725  1.044                        -0.798
    ##   Population_Density
    ## 1              1.004
    ## 2              0.083
    ## 3             -0.641
    ## 4              0.738

``` r
# Convert cluster centers to their original scale using training means and standard deviations.

original_centers <- sweep(
  kmeans_model$centers,
  2,
  train_sd,
  FUN = "*"
)

original_centers <- sweep(
  original_centers,
  2,
  train_center,
  FUN = "+"
)
```

``` r
# Display cluster centers in the original measurement units.

round(original_centers, 2)
```

    ##   Temperature Humidity PM2.5   PM10   NO2   SO2   CO Proximity_to_Industrial_Areas
    ## 1       37.97    85.92 21.09  38.46 37.04 18.29 2.22                          4.86
    ## 2       30.47    71.28 17.00  27.95 27.35 10.43 1.58                          6.57
    ## 3       25.09    59.80 10.00  15.24 19.52  5.14 1.01                         11.95
    ## 4       35.77    81.48 85.24 101.37 34.30 14.87 2.06                          5.53
    ##   Population_Density
    ## 1             649.92
    ## 2             509.98
    ## 3             399.96
    ## 4             609.63

The four cluster centers were converted to their original measurement
units through inverse standardization. Cluster 1 is characterized by
relatively high gaseous pollutant concentrations, Cluster 2 by
near-average environmental conditions, Cluster 3 by relatively low
pollutant concentrations, and Cluster 4 by high particulate matter
concentrations. Cluster 3 also has the greatest average distance from
industrial areas. These are relative, exploratory profiles rather than
official air quality categories. \## 2.5. Examining Cluster Assignments

``` r
# Inspect cluster assignments for the first ten training observations.
head(kmeans_model$cluster, 10)
```

    ##  1  2  3  4  5  6  8  9 11 12 
    ##  2  2  2  3  3  1  2  1  3  2

``` r
# Count observations in each cluster.
table(kmeans_model$cluster)
```

    ## 
    ##    1    2    3    4 
    ##  736 1328 1652  284

``` r
# Calculate the percentage of training observations in each cluster.
round(prop.table(table(kmeans_model$cluster)) * 100, 2)
```

    ## 
    ##    1    2    3    4 
    ## 18.4 33.2 41.3  7.1

All 4,000 training observations were assigned to four clusters. Cluster
3 was the largest, with 1,652 observations (41.3%), while Cluster 4 was
the smallest, with 284 observations (7.1%). In conjunction with the
cluster centers, these results indicate that the low-pollution profile
is the largest group and the high-particulate profile is the smallest.

## 2.6. Cluster Visualization

### 2.6.1. Principal Component Analysis (PCA)

``` r
# Apply principal component analysis to the standardized data.
pca_model <- prcomp(
  train_scaled,
  center = FALSE,
  scale. = FALSE
)
```

``` r
# Inspect the variance explained by the principal components.
summary(pca_model)
```

    ## Importance of components:
    ##                           PC1    PC2     PC3    PC4     PC5     PC6     PC7    PC8     PC9
    ## Standard deviation     2.2373 1.1728 0.77183 0.7446 0.66180 0.64264 0.62029 0.4657 0.12762
    ## Proportion of Variance 0.5562 0.1528 0.06619 0.0616 0.04866 0.04589 0.04275 0.0241 0.00181
    ## Cumulative Proportion  0.5562 0.7090 0.77519 0.8368 0.88546 0.93134 0.97409 0.9982 1.00000

PC1 explains 55.62% of total variance and PC2 explains 15.28%,
accounting for 70.90% together. The first two components were used
solely for visualization; the K-Means model was fitted in the original
nine-dimensional standardized feature space.

``` r
# Assign a distinct color to each cluster.
cluster_colors <- c(
  "orange",
  "steelblue",
  "seagreen",
  "firebrick"
)
```

``` r
# Calculate the mean PCA coordinates for each cluster.
pca_centers <- aggregate(
  pca_model$x[, 1:2],
  by = list(Cluster = kmeans_model$cluster),
  FUN = mean
)

round(pca_centers, 3)
```

    ##   Cluster    PC1    PC2
    ## 1       1  2.867 -0.984
    ## 2       2  0.322 -0.285
    ## 3       3 -2.149  0.217
    ## 4       4  3.565  2.621

``` r
# Plot observations colored by their cluster assignments.
plot(
  pca_model$x[, 1],
  pca_model$x[, 2],
  col = adjustcolor(
    cluster_colors[kmeans_model$cluster],
    alpha.f = 0.6
  ),
  pch = 19,
  cex = 0.7,
  main = "K-Means Clustering (K = 4)",
  xlab = "PC1 (55.62%)",
  ylab = "PC2 (15.28%)"
)

# Mark cluster centers with black crosses.
points(
  pca_centers$PC1,
  pca_centers$PC2,
  pch = 4,
  col = "black",
  cex = 2,
  lwd = 3
)

# Label the cluster centers.
text(
  pca_centers$PC1,
  pca_centers$PC2,
  labels = paste0("C", pca_centers$Cluster),
  pos = 3,
  font = 2
)

# Add a legend for cluster colors and centroid markers.
legend(
  "topright",
  legend = c(paste("Cluster", 1:4), "Centroid"),
  col = c(cluster_colors, "black"),
  pch = c(19, 19, 19, 19, 4)
)
```

![](KMeans_Air_Quality_files/figure-gfm/unnamed-chunk-63-1.png)<!-- -->
The four clusters were visualized in two dimensions using PCA, with
black crosses marking their centroids. Cluster 3 appears more compact
and Cluster 4 more dispersed in the projection. The clusters generally
occupy different regions, although some boundaries overlap. Because the
first two components explain 70.90% of total variance, the plot is only
a two-dimensional approximation of the cluster structure. \## 2.7.
Cluster Profile Visualization

``` r
# Visualize standardized cluster centers using a heatmap.
heatmap(
  t(kmeans_model$centers),
  Rowv = NA,
  Colv = NA,
  scale = "none",
  col = colorRampPalette(
    c("steelblue", "white", "firebrick")
  )(100),
  breaks = seq(-3, 3, length.out = 101),
  labCol = paste("Cluster", 1:4),
  margins = c(7, 18),
  main = "Standardized Cluster Profiles"
)
```

![](KMeans_Air_Quality_files/figure-gfm/unnamed-chunk-64-1.png)<!-- -->
The heatmap visualizes standardized cluster centers. Red shades indicate
values above the training mean, blue shades indicate values below it,
and white indicates values near the mean. The plot highlights the
relatively high gaseous pollutant concentrations in Cluster 1 and high
particulate matter concentrations in Cluster 4. \## 2.8. Overall
Evaluation of the K-Means Model

K-Means was applied to 4,000 observations and nine standardized
numerical features. The elbow method suggested four clusters. Total WCSS
was 15,413.74, and 57.17% of total variation was represented by
between-cluster variation. This ratio is not classification accuracy.

The cluster centers reveal four distinct relative profiles: high gaseous
pollution, near-average environmental conditions, low pollution, and
high particulate pollution. The low-pollution group was the largest
(41.3%), and the high-particulate group was the smallest (7.1%).

PCA and a heatmap were used to visualize the clusters. The first two
principal components explain 70.90% of total variance. The clusters
generally concentrate in different regions of the projection, with some
overlap.

K-Means is sensitive to outliers, initialization, and the choice of K.
Potentially physically invalid measurements retained in the dataset may
also influence the cluster structure. No independent test-set evaluation
was performed.

Overall, K-Means identified different air pollution profiles without
using the target variable as an input. The clusters were interpreted
through similarities in the numerical features and were not directly
mapped to the original air quality classes.
