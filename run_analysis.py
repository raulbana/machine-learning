import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def run_analysis():
    # 1. Load Data
    df = pd.read_csv('insurance.csv')
    
    # Drop duplicates (following script)
    df = df.drop_duplicates(keep='first')
    
    # 2. Preprocessing
    # One-Hot Encoding
    categorical_cols = ['sex', 'smoker', 'region']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    
    # Split Data
    # Stratify by smoker_yes as in script
    df_train, df_test = train_test_split(df_encoded, test_size=0.3, random_state=22, stratify=df_encoded['smoker_yes'])
    
    # 3. Standardization (instead of Normalization)
    non_binary_cols = ['age', 'bmi', 'children']
    scaler = StandardScaler()
    
    # Fit on Train, Transform Train and Test
    df_train_std = df_train.copy()
    df_test_std = df_test.copy()
    
    df_train_std[non_binary_cols] = scaler.fit_transform(df_train[non_binary_cols])
    df_test_std[non_binary_cols] = scaler.transform(df_test[non_binary_cols])
    
    # Create log_y
    df_train_std['log_y'] = np.log(df_train_std['charges'])
    df_test_std['log_y'] = np.log(df_test_std['charges'])
    
    # 4. Initial Model (GLM Gaussian Identity on log_y)
    # Predictors: all columns except charges, log_y
    predictors = [col for col in df_train_std.columns if col not in ['charges', 'log_y']]
    formula = 'log_y ~ ' + ' + '.join(predictors)
    
    model_init = smf.glm(formula=formula, data=df_train_std, family=sm.families.Gaussian()).fit()
    
    # 5. Outlier Removal
    influence = model_init.get_influence()
    studentized_residuals = influence.resid_studentized
    hat_values = influence.hat_matrix_diag
    
    p = model_init.df_model + 1
    n = len(df_train_std)
    hat_threshold = 2 * p / n
    residual_threshold = 2
    
    outliers_hat = np.where(hat_values > hat_threshold)[0]
    outliers_resid = np.where(np.abs(studentized_residuals) > residual_threshold)[0]
    outliers_indices = np.union1d(outliers_hat, outliers_resid)
    
    # Indices in df_train_std to drop
    # model_init.model.data.row_labels gives the index in the dataframe
    indices_to_drop = df_train_std.iloc[outliers_indices].index
    
    df_train_clean = df_train_std.drop(indices_to_drop)
    
    print(f"Removed {len(indices_to_drop)} outliers.")
    
    # 6. Final Model Fit on Cleaned Data
    model_final = smf.glm(formula=formula, data=df_train_clean, family=sm.families.Gaussian()).fit()
    
    # 7. Diagnostics
    def calculate_metrics(actual, predicted, model_obj=None):
        r2 = r2_score(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        mae = mean_absolute_error(actual, predicted)
        return r2, rmse, mae

    # Train Metrics (on Cleaned Train)
    pred_train = model_final.predict(df_train_clean)
    r2_train, rmse_train, mae_train = calculate_metrics(df_train_clean['log_y'], pred_train)
    
    # Test Metrics
    pred_test = model_final.predict(df_test_std)
    r2_test, rmse_test, mae_test = calculate_metrics(df_test_std['log_y'], pred_test)
    
    # AIC/BIC (from model object)
    aic_train = model_final.aic
    bic_train = model_final.bic
    # AIC/BIC for test set is not directly available from model object as it depends on likelihood of that specific data
    # Usually we just report what the model gives (which is based on training data)
    
    # Create Table
    results = {
        'Indicador': ['R2', 'RMSE', 'MAE', 'AIC', 'BIC'],
        'Treino': [r2_train, rmse_train, mae_train, aic_train, bic_train],
        'Teste': [r2_test, rmse_test, mae_test, np.nan, np.nan] # AIC/BIC usually reported for the model (Training)
    }
    
    results_df = pd.DataFrame(results)
    print("\n--- Diagnostic Indicators (Log Scale) ---")
    print(results_df)
    
    # Optional: Original Scale Metrics
    print("\n--- Metrics on Original Scale (Charges) ---")
    pred_train_orig = np.exp(pred_train)
    pred_test_orig = np.exp(pred_test)
    
    r2_train_orig = r2_score(df_train_clean['charges'], pred_train_orig)
    rmse_train_orig = np.sqrt(mean_squared_error(df_train_clean['charges'], pred_train_orig))
    mae_train_orig = mean_absolute_error(df_train_clean['charges'], pred_train_orig)
    
    r2_test_orig = r2_score(df_test_std['charges'], pred_test_orig)
    rmse_test_orig = np.sqrt(mean_squared_error(df_test_std['charges'], pred_test_orig))
    mae_test_orig = mean_absolute_error(df_test_std['charges'], pred_test_orig)
    
    results_orig = {
        'Indicador': ['R2', 'RMSE', 'MAE'],
        'Treino': [r2_train_orig, rmse_train_orig, mae_train_orig],
        'Teste': [r2_test_orig, rmse_test_orig, mae_test_orig]
    }
    print(pd.DataFrame(results_orig))

if __name__ == "__main__":
    run_analysis()
