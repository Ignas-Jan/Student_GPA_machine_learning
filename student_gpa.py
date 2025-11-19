from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor 
from sklearn.neighbors import KNeighborsRegressor
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns


import pandas as pd
import numpy as np

data = pd.read_csv("csv_files/GPA.csv")

df_gpa = pd.DataFrame(data)

# print(df_gpa.describe())

columns = df_gpa.columns

df_description = pd.DataFrame({
    'Feature': columns,
    'Count': ['{:.2f}'.format(df_gpa[column].count()) for column in columns],
    '% Miss': ['{:.2f}%'.format(df_gpa[column].isnull().mean() * 100) for column in columns],
    'Card.': ['{:.2f}'.format(df_gpa[column].nunique()) for column in columns],
    'Min': ['{:.2f}'.format(df_gpa[column].min()) for column in columns],
    'Q1': [df_gpa[column].quantile(0.25) for column in columns],
    'Mean': ['{:.2f}'.format(df_gpa[column].mean()) for column in columns],
    'Median': ['{:.2f}'.format(df_gpa[column].median()) for column in columns],
    'Q3': ['{:.2f}'.format(df_gpa[column].quantile(0.75)) for column in columns],
    'Max': ['{:.2f}'.format(df_gpa[column].max()) for column in columns],
    'Std. Dev.': ['{:.2f}'.format(df_gpa[column].std()) for column in columns]
})

print (df_description)

print("=" * 150)

encoder = LabelEncoder()
scaler = StandardScaler()

def group_study_time(num):
    if 0 < num < 5:
        return "Minimum study time"
    elif 5 <= num < 10:
        return "Average study time"
    elif 10 <= num < 15:
        return "High study time"
    elif 15 <= num < 20:
        return "Very high study time"

def group_absences(num):
    if 0 < num < 10:
        return "Low absences"
    elif 10 <= num < 20:
        return "Average absences"
    elif 20 <= num < 30:
        return "High absences"

    
df_gpa['StudyTimeGrp'] = df_gpa['StudyTimeWeekly'].apply(group_study_time)
df_gpa['AbsencesGrp'] = df_gpa['Absences'].apply(group_study_time)

df_gpa['StudyTimeGrp'] = encoder.fit_transform(df_gpa['StudyTimeGrp'])
df_gpa['AbsencesGrp'] = encoder.fit_transform(df_gpa['AbsencesGrp'])

# correlation_matrix = df_gpa.corr(numeric_only=True) 

# top_corr_features = correlation_matrix["GPA"].abs().sort_values(ascending=False)
# relevant_features = top_corr_features.index.tolist()
# print("Relevant features:", relevant_features)

# plt.figure(figsize=(12, 8))
# sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
# plt.title("Correlation Matrix Heatmap")
# plt.show()

# sns.histplot(df_gpa['GPA'])
# plt.show()


# features = ['StudyTimeWeekly', 'Absences', 'Tutoring', 'ParentalSupport', 'Sports', 'AbsencesGrp']

# features = ['Age','Gender', 'ParentalEducation', 'Absences', 'Tutoring','ParentalSupport',  
#             'Extracurricular', 'Sports', 'Volunteering', 'StudyTimeWeekly', 'AbsencesGrp']

features = ['Absences','Tutoring','ParentalSupport',
            'Extracurricular', 'Sports', 'Volunteering', 'StudyTimeWeekly']

x = df_gpa[features]
y = df_gpa['GPA']
    
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size= 0.2, random_state=42)

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# # Number of trees in random forest
# n_estimators = [int(x) for x in np.linspace(start = 200, stop = 2000, num = 10)]
# # Number of features to consider at every split
# max_features = ['auto', 'sqrt']
# # Maximum number of levels in tree
# max_depth = [int(x) for x in np.linspace(10, 110, num = 11)]
# max_depth.append(None)
# # Minimum number of samples required to split a node
# min_samples_split = [2, 5, 10]
# # Minimum number of samples required at each leaf node
# min_samples_leaf = [1, 2, 4]
# # Method of selecting samples for training each tree
# bootstrap = [True, False]
# # Create the random grid
# random_grid = {'n_estimators': n_estimators,
#                'max_features': max_features,
#                'max_depth': max_depth,
#                'min_samples_split': min_samples_split,
#                'min_samples_leaf': min_samples_leaf,
#                'bootstrap': bootstrap}
# print(random_grid)

# {'bootstrap': [True, False],
#  'max_depth': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, None],
#  'max_features': ['auto', 'sqrt'],
#  'min_samples_leaf': [1, 2, 4],
#  'min_samples_split': [2, 5, 10],
#  'n_estimators': [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]}


# # Use the random grid to search for best hyperparameters
# # First create the base model to tune
# rf = RandomForestRegressor()
# # Random search of parameters, using 3 fold cross validation, 
# # search across 100 different combinations, and use all available cores
# rf_random = RandomizedSearchCV(estimator = rf, param_distributions = random_grid, n_iter = 100, cv = 3, verbose=2, random_state=42, n_jobs = -1)
# # Fit the random search model
# rf_random.fit(x_train, y_train)

# print(rf_random.best_params_)

# rf_classifier = RandomForestRegressor(n_estimators=400, max_features = 'sqrt', min_samples_leaf= 1, min_samples_split= 2, 
#                                       max_depth= None, n_jobs = -1, verbose = 2, random_state=42, oob_score=True)

# # grid_search = GridSearchCV(estimator=100, param cv=5, n_jobs=-1, verbose = 2, scoring="neg_root_mean_squared_error")

# rf_classifier.fit(x_train, y_train)

# y_pred = rf_classifier.predict(x_test)

# k_folds = KFold(n_splits = 5)
# scores = cross_val_score(rf_classifier, x_train, y_train, cv = k_folds)
# print(f"Cross validation scores mean: {scores.mean()}")

# mse = mean_squared_error(y_test, y_pred)
# rmse = root_mean_squared_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)
# print(f"Mean Squared Error: {mse}")
# print(f"Root Mean Squared Error {rmse}")
# print(f"R² Score: {r2}")

# mean_gpa = df_gpa['GPA'].mean()
# print(f"Mean of GPA: {mean_gpa}")

# rmse_percentage = (rmse/ mean_gpa) * 100
# print(f"RMSE as a Percentage of Mean GPA: {rmse_percentage:.2f}%")
 
# ==================================================================================================================================================    
# KNN

# k_values = range(2,40)
# k_scores = []

# for k in k_values:
#     knn = KNeighborsRegressor(k, weights="distance")
#     score = cross_val_score(knn, x_train, y_train, cv=5, scoring="neg_root_mean_squared_error")
#     k_scores.append(score.mean())

# best_k = k_values[np.argmax(k_scores)]
# print(best_k)
   
# knn = KNeighborsRegressor(n_neighbors=7, metric='manhattan')
# knn.fit(x_train, y_train)

# y_pred = knn.predict(x_test)

# mse = mean_squared_error(y_test, y_pred)
# rmse = root_mean_squared_error(y_test, y_pred)
# r2 = r2_score(y_test, y_pred)
# print(f"Mean Squared Error: {mse}")
# print(f"Root Mean Squared Error {rmse}")
# print(f"R² Score: {r2}")

# mean_price = df_gpa["GPA"].mean()
# print(f"Mean Sale Price: {mean_price}")

# rmse_percentage = (rmse/ mean_price) * 100
# print(f"RMSE as a Percentage of Mean Price: {rmse_percentage:.2f}%")

# ================================================================================================================================================== 
# Gradient Boosting


model = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.03, max_leaf_nodes=3, max_depth = 2, random_state=42)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"Root Mean Squared Error {rmse}")
print(f"R² Score: {r2}")

mean_price = df_gpa["GPA"].mean()
print(f"Mean GPA: {mean_price}")

rmse_percentage = (rmse/ mean_price) * 100
print(f"RMSE as a Percentage of Mean GPA: {rmse_percentage:.2f}%")

# ================================================================================================================================================== 
# XGB Boosting
model = xgb()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"Root Mean Squared Error {rmse}")
print(f"R² Score: {r2}")

mean_price = df_gpa["GPA"].mean()
print(f"Mean GPA: {mean_price}")

rmse_percentage = (rmse/ mean_price) * 100
print(f"RMSE as a Percentage of Mean GPA: {rmse_percentage:.2f}%")