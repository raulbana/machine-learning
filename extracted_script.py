--- CELL ---
# Charging the dataset into a dataframe
# Importing needed libraries
import pandas as pd
import os

# Assuming the insurance.csv file is in the Colab files directory (/content/)
csv_file_path = 'insurance.csv'

# Load the data into a pandas DataFrame
try:
    df = pd.read_csv(csv_file_path)

    # Display the first few rows of the DataFrame
    display(df.head())

except FileNotFoundError:
    print(f"Error: The file '{csv_file_path}' was not found.")
    print("Please ensure that 'insurance.csv' is uploaded to your files directory.")
    df = None # Set df to None if the file is not found
--- CELL ---
# One-Hot Encoding Categorical Variables into binary (0/1) on the original df dataset

import pandas as pd

# Identify categorical columns to encode
categorical_cols = ['sex', 'smoker', 'region']

# Create dummy variables for the original df dataset
# Use dtype=int to ensure 0/1 integers
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True ,dtype=int)

print("Original df shape:", df.shape)
print("Encoded df shape:", df_encoded.shape)

print("\nEncoded df Head:")
display(df_encoded.head())

# Print the data types of the encoded columns to confirm they are integers
print("\nData types of encoded df columns:")
print(df_encoded.dtypes)

# Store the encoded dataframe
df_encoded = df_encoded
--- CELL ---
# Let´s check the data - Some descriptive statistics

display(df_encoded.describe())
--- CELL ---
# How many NA´s are there?

display(df_encoded.isnull().sum())
--- CELL ---
# Let´s delete the rows (observations) with NA´s if there is exist
# and check it again

df_processed = df_encoded.dropna()
display(df_encoded.isnull().sum())
--- CELL ---
# Are there duplicated rows in the dataset?

duplicate_rows = df_encoded.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_rows}")
--- CELL ---
# Display duplicate rows
duplicate_rows_df = df_encoded[df_encoded.duplicated()]
display(duplicate_rows_df)
--- CELL ---
# Find the other duplicate row
# We can filter the original df_processed based on the values of the duplicate row
duplicate_values = duplicate_rows_df.iloc[0]

# Find all rows that match the duplicate row's values (excluding the duplicate itself if needed, but in this case we expect two identical rows)
other_duplicate_rows = df_encoded[
    (df_processed['age'] == duplicate_values['age']) &
    (df_processed['bmi'] == duplicate_values['bmi']) &
    (df_processed['children'] == duplicate_values['children']) &
    (df_processed['charges'] == duplicate_values['charges']) &
    (df_processed['sex_male'] == duplicate_values['sex_male']) &
    (df_processed['smoker_yes'] == duplicate_values['smoker_yes']) &
    (df_processed['region_northwest'] == duplicate_values['region_northwest']) &
    (df_processed['region_southeast'] == duplicate_values['region_southeast']) &
    (df_processed['region_southwest'] == duplicate_values['region_southwest'])
]

display(other_duplicate_rows)
--- CELL ---
# we can drop the duplicated doing that:

# Drop duplicate rows, keeping the first occurrence
df_cleaned = df_encoded.drop_duplicates(keep='first')

print(f"Shape of the DataFrame after removing duplicates: {df_cleaned.shape}")

# Verify if there are any remaining duplicate rows
remaining_duplicate_rows = df_cleaned.duplicated().sum()
print(f"Number of duplicate rows remaining: {remaining_duplicate_rows}")
--- CELL ---
# Let´s inspect the dataset and variables after all cleaned

display(df_cleaned.describe())
--- CELL ---
# Generate a correlation matrix for the specified variables
correlation_cols = ['age', 'bmi', 'children', 'charges', 'sex_male', 'smoker_yes']
correlation_matrix = df_cleaned[correlation_cols].corr()

# Display the correlation matrix
display(correlation_matrix)
--- CELL ---
# Let´s split the sample into train (70%) and test (30%), but hold the % smoker_yes
# (high correlation with charges) because it´s more important for the charges

from sklearn.model_selection import train_test_split

# Split the data, stratifying by the 'hiqual' column
df_train, df_test = train_test_split(df_cleaned, test_size=0.3, random_state=22, stratify=df_cleaned['smoker_yes'])

print("Shape of training data:", df_train.shape)
print("Shape of testing data:", df_test.shape)
--- CELL ---
# Let´s test the distribution of 'charges' the dependent variable to
# adjust the GLM family function

# Install the library to check the pdf (probability distribution function) of our 'y' variable
!pip install distfit -q
--- CELL ---
# Import library/function to test the pdf(s) and plot it and other libraries needed
# From the distfit library import the class distfit
from distfit import distfit
import numpy as np
import matplotlib.pyplot as plt

# Define the variable for the test
y = df_train['charges']

# Initialize
dfit = distfit(todf=True) # this 'todf=True' means that the results are in a pandas dataframe

# fit dfit with the 'y' data to plot
dfit.fit_transform(y)

dfit.plot()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(5, 5) # Set the size in inches (width, height)
plt.tight_layout() # adjust subplot parameters so that the plotting area is
#                    tight within the figure, thus preventing labels, titles,
#                    or axes from overlapping.

plt.show() # Make sure the plot is displayed
--- CELL ---
# Make plot of the RSS (Residual Sum of Squares)
import matplotlib.pyplot as plt

dfit.plot_summary()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(9, 5) # Set a reasonable size for the summary plot

plt.tight_layout()
plt.show()
--- CELL ---
# We don´t have a pareto function in the GLM family, but we have gamma function and
# normal/gaussian function, if we apply log in y and, this can be normal.
# So let´s try with the log(y) because the pdf seemed lognormal

# Import library/function to test the pdf(s) and plot it and other libraries needed
# From the distfit library import the class distfit
from distfit import distfit
import numpy as np
import matplotlib.pyplot as plt

# Define the variable for the test
y = df_train['charges']

# Add a small constant to avoid log(0)
ylog = np.log(y)


# Initialize
dfit = distfit(todf=True) # this 'todf=True' means that the results are in a pandas dataframe

# fit dfit with the 'ylog' data to plot
dfit.fit_transform(ylog)

dfit.plot()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(6, 6) # Set the size in inches (width, height)
plt.tight_layout() # adjust subplot parameters so that the plotting area is
#                    tight within the figure, thus preventing labels, titles,
#                    or axes from overlapping.

plt.show() # Make sure the plot is displayed
--- CELL ---
# Make plot
import matplotlib.pyplot as plt
dfit.plot_summary()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(9, 5) # Set a reasonable size for the summary plot

plt.tight_layout()
plt.show()
--- CELL ---
# let´s check --> normal x genextreme
((0.0853542 / 0.0826065)-1)*100

# The diference in the RSS between normal and genextreme pdf functions
# is only 3.3%, very small
--- CELL ---
# Creating a log_y variable in the datasets for working
# with Gaussian GLM family funtion

df_train['log_y'] = np.log(df_train['charges'])
df_test['log_y'] = np.log(df_test['charges'])
--- CELL ---
# Normalize the non-binary variables in the train dataset using min and max
# values from the training set. Then apply the same transformation to the test set.
# we don´t normalized the 'charges' variable, it´s in log-natural

non_binary_cols = ['age', 'bmi', 'children']

binary_cols = ['sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest']

# Ensure df_train and df_test are available and non_binary_cols are defined
if 'df_train' in locals() and df_train is not None and \
   'df_test' in locals() and df_test is not None and \
   'non_binary_cols' in locals() and non_binary_cols is not None:

    # Select only the non-binary variables from the training data
    df_train_non_binary = df_train[non_binary_cols]

    # Calculate the minimum and maximum of the training data (non-binary columns)
    min_train = df_train_non_binary.min()
    max_train = df_train_non_binary.max()

    print("Minimum of training data (non-binary variables):")
    display(min_train)

    print("\nMaximum of training data (non-binary variables):")
    display(max_train)


    # Normalize the non-binary variables in the train dataset
    # Create a copy to store normalized data
    df_train_normalized = df_train.copy()
    for col in non_binary_cols:
        # Apply normalization formula: (x - min) / (max - min)
        df_train_normalized[col] = (df_train_normalized[col] - min_train[col]) / (max_train[col] - min_train[col])

    # Normalize the non-binary variables in the test dataset using the min and max from the training set
    # Create a copy to store normalized data
    df_test_normalized = df_test.copy()
    for col in non_binary_cols:
        # Apply normalization formula using min/max from training set
        df_test_normalized[col] = (df_test_normalized[col] - min_train[col]) / (max_train[col] - min_train[col])


    print("\nNormalized Training Data (first 5 rows):")
    display(df_train_normalized.head())

    print("\nNormalized Testing Data (first 5 rows):")
    display(df_test_normalized.head())

else:
    print("Error: Required data (df_train, df_test, or non_binary_cols) not found.")
    df_train_normalized = None
    df_test_normalized = None
--- CELL ---
print(f"The shape of df_train_normalized is: {df_train_normalized.shape}")
print(f"The shape of df_test_normalized is: {df_test_normalized.shape}")
--- CELL ---
# Let´s check if the normalization changed the distribution

# Import library/function to test the pdf(s) and plot it and other libraries needed
# From the distfit library import the class distfit
from distfit import distfit
import numpy as np
import matplotlib.pyplot as plt

# Define the variable for the test
log_y = df_train_normalized['log_y']

# Initialize
dfit = distfit(todf=True) # this 'todf=True' means that the results are in a pandas dataframe

# fit dfit with the 'ylog' data to plot
dfit.fit_transform(log_y)

dfit.plot()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(6, 6) # Set the size in inches (width, height)
plt.tight_layout() # adjust subplot parameters so that the plotting area is
#                    tight within the figure, thus preventing labels, titles,
#                    or axes from overlapping.

plt.show() # Make sure the plot is displayed
--- CELL ---
# Make plot
import matplotlib.pyplot as plt
dfit.plot_summary()

fig = plt.gcf() # Get the current figure
fig.set_size_inches(9, 5) # Set a reasonable size for the summary plot

plt.tight_layout()
plt.show()
--- CELL ---
# let´s check --> normal x genextreme
((0.0853542 / 0.0826065)-1)*100

# The diference in the RSS between normal and genextreme pdf functions
# is only 3.3%, very small
--- CELL ---
df_train_normalized.describe()
--- CELL ---
# Fitting the model for gaussian "log_y" variable and using the cannonical
# (first option or usual) link function, which is the identity function

# Import statsmodels
import statsmodels.api as sm
from statsmodels.formula.api import glm

# Define model formula
formula = "log_y ~ age + bmi + children + sex_male + smoker_yes + region_northwest + region_southeast + region_southwest"

# sex_male, smoker_yes, region_xx are binary variables, other way to set the categorical variables

# Fit the model
model1 = glm(formula=formula,
            data=df_train_normalized,
            family=sm.families.Gaussian()).fit()

# Summarizing the model
print(model1.summary())
--- CELL ---
# Alternative way to set the model, same results, but explicitly call the
# canonical link function = Identity

model1x = glm(formula=formula,
            data=df_train_normalized,
            family=sm.families.Gaussian(link=sm.families.links.Identity())).fit()

# Summarizing the model
print(model1x.summary())
--- CELL ---
# Looking for non-linear relationships betweem the "log_y" variable and the
# transformed predictors, building transformed preditors (Xs):log, power, etc.

import pandas as pd
import numpy as np
from itertools import combinations

# Define the original predictor variables from the model (excluding the
# dependent variable 'log_y')
original_predictors = ['sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest', 'age', 'bmi', 'children']

# Identify continuous variables
# 'sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest' are not continuous in the sense of needing power
# transformations tested this way
continuous_vars = ['age', 'bmi', 'children']

# Define categorical variables (those treated with C() in formulas)
# Note: In this context, since they are already dummy variables (0/1),
# treating them as categorical for interactions is appropriate.
categorical_vars = ['sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest']

# --- Generate Potential Terms ---

# List to store all potential terms (as formula strings) to test
all_terms_to_test_formula_str = []

# 1. Add original predictor terms (these are already in the initial model,
# but we can include them in the list of potential terms for completeness
# or if we were doing forward selection. For backward, they start in the model)
# Let's focus on adding *new* potential terms (transformations and interactions)
# and assume original terms are in the base model.

# 2. Power terms for continuous variables
powers_to_test = [2, 3, 0.5, -1] # Squared, Cubed, Sqrt, Inverse
power_names = {2: '_sq', 3: '_cubed', 0.5: '_sqrt', -1: '_inv'}

for var in continuous_vars:
    for power in powers_to_test:
        # Create a string representation for the power term in a formula
        if power == 0.5:
            # Represent sqrt(var) - need to create actual column later
             all_terms_to_test_formula_str.append(f'{var}_sqrt')
        elif power == -1:
             # Represent 1/var - need to create actual column later
             all_terms_to_test_formula_str.append(f'{var}_inv')
        else:
            # Represent var**power using I() for literal interpretation by patsy
            all_terms_to_test_formula_str.append(f'I({var}**{power})')


# 3. Log-transformed terms for continuous variables
for var in continuous_vars:
    # Represent log(var) - need to create actual column later
    all_terms_to_test_formula_str.append(f'log_{var}')


# 4. Pairwise Interaction terms between all original predictors
# Use the list of all original predictors to generate combinations
for term1, term2 in combinations(original_predictors, 2):
    # Create a string representation for the interaction term in a formula
    # Use the format 'term1:term2'
    all_terms_to_test_formula_str.append(f'{term1}:{term2}')


print("List of potential predictor terms to test individually (as formula strings):")
# Remove duplicates if any (though unlikely with transformations and interactions)
all_terms_to_test_formula_str = list(set(all_terms_to_test_formula_str))
# Sort for consistent output (optional)
all_terms_to_test_formula_str.sort()

display(all_terms_to_test_formula_str)

# We will need to create the actual columns for sqrt, inverse, and log terms in
# the dataframe before fitting models with those terms. Interaction terms
# are handled by patsy if the component columns exist.

# Identify which terms require creating new columns in the dataframe
# This list is mainly informative for the next step where columns are created.
terms_requiring_new_columns = [term for term in all_terms_to_test_formula_str if '_sqrt' in term or '_inv' in term or 'log_' in term or 'I(' in term]

print("\nTerms requiring new columns to be created in the DataFrame (before testing):")
# Sort for consistent output
terms_requiring_new_columns.sort()
display(terms_requiring_new_columns)
--- CELL ---
# Creating the variables and testing it against log_y

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import glm # Still import glm for formula parsing if needed, but not for final fit
import re # Import regex for parsing term names
from itertools import combinations # Import combinations for interaction terms

# Ensure df_train_normalized is available
if 'df_train_normalized' in locals() and df_train_normalized is not None:

    # Use a copy of the normalized training data for individual testing and column creation
    df_train_working = df_train_normalized.copy()

    # Define original predictor variables (excluding the dependent variable 'log_y' and the original 'charges')
    # Use the column names from the normalized data - these should match the original ones
    original_predictors = [col for col in df_train_normalized.columns if col != 'log_y' and col != 'charges']


    # Identify continuous variables
    continuous_vars = ['age', 'bmi', 'children']


    # --- Handle Zero Values for Transformations (Log and Inverse) ---
    # Replace exact zero values in continuous variables with epsilon BEFORE transformations
    # This prevents log(0) or 1/0 errors

    epsilon = 1e-6 # Small value to avoid log(0) or division by zero

    for var in continuous_vars:
        # Only apply this if the variable will undergo log or inverse transformation
        # and has zero values. Check if min is exactly 0.
        if df_train_working[var].min() == 0:
             # Check if log or inverse transformation will be applied to this variable
             # Assume log and inv are intended for all continuous_vars with zeros.
             print(f"Replacing zero values in '{var}' with epsilon {epsilon} for log/inverse transformations.")
             df_train_working[var] = df_train_working[var].replace(0, epsilon)


    # --- Identify Individually Significant Transformed Predictors ---

    # List to store individually significant transformed predictor terms (as formula strings)
    significant_transformed_terms = []
    significance_level = 0.05 # Significance level for individual tests

    print("Testing individual transformed predictors for significance on normalized data:")


    for var in continuous_vars:
        # Calculate and test log term (log(X))
        log_col_name = f'log_{var}'
        # Check if original normalized values (potentially with epsilon) are positive before taking log
        if df_train_working[var].min() > 0: # Should be true if 0s were replaced with epsilon
            df_train_working[log_col_name] = np.log(df_train_working[var]) # Apply log
            try:
                model_log = glm(formula=f"log_y ~ {log_col_name}", data=df_train_working, family=sm.families.Gaussian()).fit()
                if model_log.pvalues[log_col_name] < significance_level:
                    significant_transformed_terms.append(log_col_name)
                    print(f"  - '{log_col_name}' is individually significant (p={model_log.pvalues[log_col_name]:.4f})")
            except Exception as e:
                print(f"Could not fit model for '{log_col_name}': {e}. Skipping.")
        else:
             # This else block should ideally not be reached if 0s were replaced with epsilon
             print(f"Skipping '{log_col_name}' due to non-positive values ({df_train_working[var].min():.4f}) in normalized column '{var}'.")


        # Calculate and test squared term (X^2) - use I() for formula
        sq_term_formula = f'I({var}**2)'
        sq_col_name = f'{var}_sq' # Use a simple column name for dataframe
        df_train_working[sq_col_name] = df_train_working[var]**2
        try:
            # Fit using the column name in the dataframe
            model_sq = glm(formula=f"log_y ~ {sq_col_name}", data=df_train_working, family=sm.families.Gaussian()).fit()
            if model_sq.pvalues[sq_col_name] < significance_level:
                 significant_transformed_terms.append(sq_term_formula)
                 print(f"  - '{sq_term_formula}' is individually significant (p={model_sq.pvalues[sq_col_name]:.4f})")
        except Exception as e:
            print(f"Could not fit model for '{sq_term_formula}': {e}. Skipping.")


        # Calculate and test cubed term (X^3) - use I() for formula
        cubed_term_formula = f'I({var}**3)'
        cubed_col_name = f'{var}_cubed'
        df_train_working[cubed_col_name] = df_train_working[var]**3
        try:
            model_cubed = glm(formula=f"log_y ~ {cubed_col_name}", data=df_train_working, family=sm.families.Gaussian()).fit()
            if model_cubed.pvalues[cubed_col_name] < significance_level:
                significant_transformed_terms.append(cubed_term_formula)
                print(f"  - '{cubed_term_formula}' is individually significant (p={model_cubed.pvalues[cubed_col_name]:.4f})")
        except Exception as e:
            print(f"Could not fit model for '{cubed_term_formula}': {e}. Skipping.")

        # Calculate and test Power 1/2 term (sqrt(X)) - use a simple name for formula/column
        sqrt_col_name = f'{var}_sqrt'
        # Check if original normalized values are non-negative before taking sqrt
        # Normalized values are in [0, 1], so min is >= 0. sqrt(0) is valid.
        if df_train_working[var].min() >= 0:
            df_train_working[sqrt_col_name] = np.sqrt(df_train_working[var]) # Apply sqrt
            try:
                model_sqrt = glm(formula=f"log_y ~ {sqrt_col_name}", data=df_train_working, family=sm.families.Gaussian()).fit()
                if model_sqrt.pvalues[sqrt_col_name] < significance_level:
                    significant_transformed_terms.append(sqrt_col_name)
                    print(f"  - '{sqrt_col_name}' is individually significant (p={model_sqrt.pvalues[sqrt_col_name]:.4f})")
            except Exception as e:
                print(f"Could not fit model for '{sqrt_col_name}': {e}. Skipping.")
        else:
             # This else block should ideally not be reached with normalized data min >= 0.
             print(f"Skipping '{sqrt_col_name}' due to negative values ({df_train_working[var].min():.4f}) in normalized column '{var}'.")


        # Calculate and test Power -1 term (1/X) - use a simple name for formula/column
        inv_col_name = f'{var}_inv'
         # Check if original normalized values (potentially with epsilon) are non-zero before taking inverse
        if df_train_working[var].min() != 0: # Should be true if 0s were replaced with epsilon
             df_train_working[inv_col_name] = 1 / (df_train_working[var]) # Apply inverse
             try:
                 model_inv = glm(formula=f"log_y ~ {inv_col_name}", data=df_train_working, family=sm.families.Gaussian()).fit()
                 if model_inv.pvalues[inv_col_name] < significance_level:
                     significant_transformed_terms.append(inv_col_name)
                     print(f"  - '{inv_col_name}' is individually significant (p={model_inv.pvalues[inv_col_name]:.4f})")
             except Exception as e:
                 print(f"Could not fit model for '{inv_col_name}': {e}. Skipping.")
        else:
             # This else block should ideally not be reached if 0s were replaced with epsilon
             print(f"Skipping '{inv_col_name}' due to zero values ({df_train_working[var].min():.4f}) in normalized column '{var}'.")


    print("\nIndividually Significant Transformed Predictors (p < 0.05):")
    significant_transformed_terms = list(set(significant_transformed_terms)) # Remove duplicates
    display(significant_transformed_terms)


    # --- Identify Individually Significant Interaction Predictors ---

    # List to store individually significant interaction predictor terms (as formula strings)
    significant_interaction_terms = []

    print("\nTesting individual interaction predictors for significance on normalized data:")

    # Generate pairwise interaction terms between all original predictors
    # Use the original_predictors list which contains all columns except log_y and charges
    potential_interaction_terms = [f'{term1}:{term2}' for term1, term2 in combinations(original_predictors, 2)]

    for interaction_term_formula_str in potential_interaction_terms:
        try:
            # Fit an individual GLM model for the interaction term
            # Use the working data which has original normalized columns (potentially with epsilon for zeros)
            model_interaction = glm(formula=f"log_y ~ {interaction_term_formula_str}",
                                    data=df_train_working,
                                    family=sm.families.Gaussian()).fit()

            # The coefficient name for an interaction term in pvalues is the term string itself
            if interaction_term_formula_str in model_interaction.pvalues:
                p_value = model_interaction.pvalues[interaction_term_formula_str]

                # Check for significance
                if p_value < significance_level:
                    significant_interaction_terms.append(interaction_term_formula_str)
                    print(f"  - '{interaction_term_formula_str}' is individually significant (p={p_value:.4f})")
            
        except Exception as e:
            print(f"Could not fit model for interaction term '{interaction_term_formula_str}': {e}. Skipping.")

    print("\nIndividually Significant Interaction Predictors (p < 0.05):")
    significant_interaction_terms = list(set(significant_interaction_terms)) # Remove duplicates
    display(significant_interaction_terms)


    # --- Create Columns for Significant Transformed Predictors in df_train_normalized ---
    # We need to add the actual columns to the original df_train_normalized DataFrame
    # based on the significant_transformed_terms list.
    # Handle 'I()' terms by creating the corresponding calculated column.
    # Interaction terms are handled by patsy if the component columns exist in the data frame.

    print("\nCreating columns for significant transformed predictors in df_train_normalized...")

    # Keep track of the actual column names created in df_train_normalized for transformed terms
    created_transformed_col_names = []
    terms_to_remove_from_significant_list = [] # List to track terms to remove if column creation fails

    for term in significant_transformed_terms:
        if term.startswith('I(') and term.endswith(')'):
            # Handle I(var**power) terms
            match = re.search(r'I\((.*?)\*\*(.*?)\)', term)
            if match:
                original_var = match.group(1).strip()
                power = float(match.group(2).strip())
                # Create a valid column name from the original term representation
                col_name_for_df = term.replace('I(','').replace(')','').replace('**','_power_').replace('.','_').replace('-','minus')

                if original_var in df_train_normalized.columns:
                     # Check original normalized value conditions before applying transformation
                     create_column = True
                     # Apply transformation to normalized data (which might have epsilon replaced values).
                     # No need for explicit checks here as zeros should be handled before this point for negative powers.
                     df_train_normalized[col_name_for_df] = df_train_normalized[original_var] ** power # Apply transformation
                     print(f"  - Created column '{col_name_for_df}' for term '{term}'")
                     created_transformed_col_names.append(col_name_for_df)

                else:
                     print(f"Warning: Original variable '{original_var}' not found in df_train_normalized to create column for term '{term}'. Skipping.")
                     terms_to_remove_from_significant_list.append(term)


        elif '_sqrt' in term or '_inv' in term or 'log_' in term:
            # Handle log_var, var_sqrt, var_inv terms (assuming they are already simple column names)
            original_var_match = re.search(r'(log|sqrt|inv)_?(.*)', term)
            if original_var_match:
                 transform_type = original_var_match.group(1)
                 # Handle cases like 'log_age' where original var is part after underscore
                 original_var = original_var_match.group(2) if original_var_match.group(2) else term.split('_')[0] # Simple split for other cases


                 if original_var in df_train_normalized.columns:
                      col_name_for_df = term # The name is already in column format

                      # Apply transformation to normalized data (which might have epsilon replaced zeros)
                      # No need for explicit checks here as zeros should be handled before this point for log/inv
                      if transform_type == 'log':
                           df_train_normalized[col_name_for_df] = np.log(df_train_normalized[original_var]) # Apply log
                      elif transform_type == 'sqrt':
                           df_train_normalized[col_name_for_df] = np.sqrt(df_train_normalized[original_var]) # Apply sqrt
                      elif transform_type == 'inv':
                           df_train_normalized[col_name_for_df] = 1 / (df_train_normalized[original_var]) # Apply inverse

                      print(f"  - Created column '{col_name_for_df}' for term '{term}'")
                      created_transformed_col_names.append(col_name_for_df)

                 else:
                      print(f"Warning: Original variable '{original_var}' not found in df_train_normalized to create column for term '{term}'. Skipping.")
                      terms_to_remove_from_significant_list.append(term)
            else:
                 print(f"Warning: Could not parse term '{term}' for column creation. Skipping.")
                 terms_to_remove_from_significant_list.append(term)


        else:
            # Simple terms that were individually significant (shouldn't be in this list based on logic, but as safeguard)
            if term not in df_train_normalized.columns:
                 print(f"Warning: Significant term '{term}' is not a transformed term and not found as column in df_train_normalized. Removing from significant terms.")
                 terms_to_remove_from_significant_list.append(term)

    # Remove terms from the significant_transformed_terms list if column creation failed
    significant_transformed_terms = [term for term in significant_transformed_terms if term not in terms_to_remove_from_significant_list]

    # For the formula, simple named transformed terms needs I() if they are not original predictor names
    significant_transformed_terms_for_formula = []
    for term in significant_transformed_terms:
        # Check if the term is a simple named transformed term (not an original predictor and contains '_')
        if '_' in term and not ':' in term and term not in original_predictors:
             significant_transformed_terms_for_formula.append(f'I({term})')
        else: # I() terms or original predictors (shouldn't be here) or interaction terms (not in this list)
             significant_transformed_terms_for_formula.append(term)


    print("\nFinal list of significant transformed terms (as formula strings):")
    display(significant_transformed_terms_for_formula)


    # --- Fit New Regression Including Original, Significant Transformed, and Significant Interaction Predictors ---

    # Define the original predictor formula parts (excluding the dependent variable)
    # We'll build this dynamically from the original_predictors list
    original_predictor_terms_str = "+".join(original_predictors)

    # Combine original predictors, significant transformed terms (as formula strings), and significant interaction terms (as formula strings)
    # Ensure uniqueness just in case
    all_predictor_terms_for_formula_list = original_predictors + significant_transformed_terms_for_formula + significant_interaction_terms
    all_predictor_terms_for_formula_list = list(set(all_predictor_terms_for_formula_list)) # Remove duplicates


    # --- Check for NaN or Inf in the columns used for the final formula ---
    # This check must be done on the df_train_normalized *after* adding the transformed columns
    problematic_cols = []
    print("\nChecking final df_train_normalized for NaN or Inf values in predictor columns...")

    # Need to get the actual column names that will be used by patsy from the formula
    # This is tricky with patsy formulas. A simpler approach is to check all columns
    # in df_train_normalized that are *not* the dependent variable.
    cols_to_check = [col for col in df_train_normalized.columns if col != 'log_y']

    for col in cols_to_check:
        # Check for NaN or Inf specifically in the columns of df_train_normalized
        if df_train_normalized[col].isnull().values.any() or np.isinf(df_train_normalized[col].values).any():
            print(f"  - Column '{col}' contains NaN or Inf values.")
            problematic_cols.append(col)


    # If problematic columns are found, remove the terms from the formula list that rely on these columns
    if problematic_cols:
        print("\nProblematic columns found. Removing corresponding terms from the final formula.")
        final_predictor_terms_list = []
        removed_terms_count = 0

        # Create a mapping from column names (potentially problematic) to the original term strings
        col_to_term_map = {}
        for term_str in all_predictor_terms_for_formula_list:
             # Simple term name
             if term_str in df_train_normalized.columns:
                  col_to_term_map[term_str] = term_str
             # I() term: map the created column name back to the term string
             elif term_str.startswith('I(') and term_str.endswith(')'):
                  col_name_for_df = term_str.replace('I(','').replace(')','').replace('**','_power_').replace('.','_').replace('-','minus')
                  if col_name_for_df in df_train_normalized.columns:
                       col_to_term_map[col_name_for_df] = term_str
             # Simple transformed names (log_, _sqrt, _inv) - map column name to term string
             elif '_' in term_str and not ':' in term_str and term_str in df_train_normalized.columns:
                  col_to_term_map[term_str] = term_str
             # Interaction terms: the column name in df_train_normalized is the component name
             # Need to map the component column name back to the interaction term string
             elif ':' in term_str:
                  parts = term_str.split(':')
                  # For interaction term "A:B", if "A" is problematic, remove the term.
                  # So, map component names to the interaction term string.
                  for part in parts:
                       if part in df_train_normalized.columns:
                            # Avoid overwriting if a component is part of multiple interactions
                            if part not in col_to_term_map or col_to_term_map[part] != term_str:
                                 # Append the interaction term to the list for this component
                                 if part not in col_to_term_map:
                                      col_to_term_map[part] = [term_str]
                                 else:
                                      if isinstance(col_to_term_map[part], list):
                                           if term_str not in col_to_term_map[part]:
                                                col_to_term_map[part].append(term_str)
                                      else: # Was a simple term or I() term mapping, convert to list
                                           col_to_term_map[part] = [col_to_term_map[part], term_str]


        # Iterate through the original list of terms and decide whether to keep or remove
        terms_actually_removed = set() # Use a set to track terms removed
        for term in all_predictor_terms_for_formula_list:
            term_should_be_removed = False

            # Check if the term itself is a problematic column name
            if term in problematic_cols:
                 term_should_be_removed = True
            # Check if the term is an I() term whose corresponding column name is problematic
            elif term.startswith('I(') and term.endswith(')'):
                col_name_for_df = term.replace('I(','').replace(')','').replace('**','_power_').replace('.','_').replace('-','minus')
                if col_name_for_df in problematic_cols:
                     term_should_be_removed = True
            # Check if the term is a simple transformed name (log_, _sqrt, _inv) and its column name is problematic
            elif '_' in term and not ':' in term and term in problematic_cols:
                 term_should_be_removed = True
            # Check if the term is an interaction term and any of its component columns are problematic
            elif ':' in term:
                parts = term.split(':')
                if any(part in problematic_cols for part in parts):
                     term_should_be_removed = True

            if term_should_be_removed:
                if term not in terms_actually_removed: # Prevent double counting if a term matches multiple criteria
                     print(f"  - Removing term '{term}' from final formula due to NaN/Inf in component columns.")
                     terms_actually_removed.add(term)
            else:
                final_predictor_terms_list.append(term) # Keep the term

        removed_terms_count = len(terms_actually_removed)
        all_predictor_terms_for_formula_list = final_predictor_terms_list # Use the cleaned list for the formula
        print(f"Removed {removed_terms_count} terms from the final formula due to NaN/Inf.")

    else:
        print("No NaN or Inf values found in predictor columns.")


    # Construct the final formula for the new model
    if all_predictor_terms_for_formula_list:
         new_model_formula = f"log_y ~ {' + '.join(all_predictor_terms_for_formula_list)}"
    else:
         new_model_formula = "log_y ~ 1" # Only intercept if all predictors removed


    print(f"\nFitting new model with formula: {new_model_formula}")

    # Fit the new GLM model
    try:
        # Use df_train_normalized which now has columns for significant transformed terms
        # Interaction terms are handled by patsy using the original columns in df_train_normalized
        new_model_combined = glm(formula=new_model_formula,
                                 data=df_train_normalized,
                                 family=sm.families.Gaussian()).fit(max_iter=1000)

        # Summarize the new model
        print("\nSummary of the new combined model (Original + Significant Transformed + Significant Interactions, cleaned):")
        print(new_model_combined.summary())

    except Exception as e:
        print(f"Error fitting the new combined model: {e}")
        new_model_combined = None

else:
    print("Error: df_train_normalized not found. Please ensure it was created successfully.")
    new_model_combined = None
--- CELL ---
# Checking for multicollinearity

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import numpy as np

# Ensure new_model_combined is available
if 'new_model_combined' in locals() and new_model_combined is not None:

    print("Calculating VIFs for predictors in the new combined model...")

    # Get the design matrix (exog) from the fitted model
    X_design = new_model_combined.model.exog

    # Get the names of the predictors from the design matrix (excluding intercept)
    predictor_names = [name for name in new_model_combined.model.exog_names if name != 'const']

    if not predictor_names:
        print("No predictor terms in the model to calculate VIFs for.")
    else:
        # Calculate VIF for each predictor
        vif_data = pd.DataFrame()
        vif_data["feature"] = predictor_names

        # Need to get the correct index for each predictor in the design matrix (X_design)
        # The index in X_design corresponds to the order in model.model.exog_names
        exog_names_list = list(new_model_combined.model.exog_names)

        vif_data["VIF"] = [variance_inflation_factor(X_design, exog_names_list.index(col))
                           for col in predictor_names]

        # Sort by VIF in descending order
        vif_data = vif_data.sort_values(by="VIF", ascending=False)

        print("\nVariance Inflation Factors (VIFs) for predictors in the combined model:")
        display(vif_data)

else:
    print("Error: 'new_model_combined' not found.")
--- CELL ---
# A stepwise process for dropping variables with high VIF - Multicollinearity

import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import glm # Import glm for fitting models by formula
from statsmodels.stats.outliers_influence import variance_inflation_factor
import numpy as np
import re # Import regex for parsing term names

# Ensure new_model_combined and df_train_normalized are available
if 'new_model_combined' in locals() and new_model_combined is not None and \
   'df_train_normalized' in locals() and df_train_normalized is not None:

    print("Starting backward stepwise selection based on VIF (threshold > 5.0)...")

    # Get the initial set of predictor names from the new_model_combined (excluding intercept)
    # Exclude both 'const' and 'Intercept'
    current_predictor_names = [name for name in new_model_combined.model.exog_names if name != 'const' and name != 'Intercept']

    vif_threshold = 5.0 # VIF threshold for removal, corrected as specified by the user

    print(f"Using VIF threshold of > {vif_threshold} for removal.")


    # Store the best predictors found so far (initially the full set)
    best_predictor_names_vif = current_predictor_names.copy()
    best_model_vif = None # To store the fitted model for the best predictor set

    step_count = 0
    max_steps = len(current_predictor_names) + 5 # Add a safeguard for max steps

    # Keep track of previous predictor sets to detect loops
    previous_predictor_sets = []

    while step_count < max_steps: # Add max_steps condition
        step_count += 1
        print(f"\n--- Step {step_count} ---")
        print(f"Current predictors: {best_predictor_names_vif}")

        # Check if the current set of predictors is the same as a previous one (potential loop)
        current_set_sorted = sorted(best_predictor_names_vif)
        if current_set_sorted in previous_predictor_sets:
            print("Loop detected: Current predictor set is the same as a previous step. Stopping.")
            # The last successfully fitted model (before the loop) is the best we got.
            # If best_model_vif is None here, it means the loop happened in the first step.
            # In that case, the initial model (new_model_combined) might be the best.
            # Let's return the last successfully fitted model if available.
            break # Exit the loop
        previous_predictor_sets.append(current_set_sorted)


        # If no predictors are left, stop. Fit intercept-only model.
        if not best_predictor_names_vif:
             print("No predictor terms remaining in the model. Stopping.")
             best_model_vif = glm(formula="log_y ~ 1", data=df_train_normalized, family=sm.families.Gaussian()).fit(max_iter=1000) # Fit intercept-only model
             break


        # Reconstruct the formula from the current predictor names
        dependent_variable = 'log_y' # Assuming log_y is the dependent variable name
        current_formula = f"{dependent_variable} ~ {' + '.join(best_predictor_names_vif)}"


        try:
            # Fit the GLM model with the current formula
            model = glm(formula=current_formula,
                        data=df_train_normalized, # Use the normalized data
                        family=sm.families.Gaussian()).fit(max_iter=1000)

            # Store the model as the best so far in case we stop in the next iteration
            best_model_vif = model
            best_formula_vif = current_formula # Store the formula too

            # Get the design matrix (exog) from the fitted model to calculate VIFs
            X_design = model.model.exog

            # Get the names of the predictors from the design matrix (excluding intercept)
            predictor_names_in_model = [name for name in model.model.exog_names if name != 'const' and name != 'Intercept']

            if not predictor_names_in_model:
                 print("No predictor terms in the fitted model to calculate VIFs for. Stopping.")
                 break # Should be caught by the 'if not best_predictor_names_vif' check, but safeguard


            # Calculate VIF for each predictor in the fitted model
            vif_data = pd.DataFrame()
            vif_data["feature"] = predictor_names_in_model

            # Get the correct index for each predictor in the design matrix (X_design)
            exog_names_list = list(model.model.exog_names)

            # Ensure the feature name is in the exog_names_list before getting index
            vif_data["VIF"] = [variance_inflation_factor(X_design, exog_names_list.index(col))
                               for col in predictor_names_in_model if col in exog_names_list]


            # Sort by VIF in descending order
            vif_data = vif_data.sort_values(by="VIF", ascending=False)

            print("Current VIFs:")
            display(vif_data)

            # Find predictors with VIF > threshold
            high_vif_predictors = vif_data[vif_data['VIF'] > vif_threshold]

            if high_vif_predictors.empty:
                # If no predictors have VIF > threshold, stop
                print(f"All remaining predictor terms have VIF <= {vif_threshold}. Stopping.")
                # best_model_vif and best_formula_vif already store the current model
                break # Exit the loop

            else:
                # Find the predictor with the highest VIF among those above the threshold
                term_to_remove_vif_name = high_vif_predictors.iloc[0]["feature"]
                max_vif = high_vif_predictors.iloc[0]["VIF"]

                # Remove the term from the list of current predictor names (best_predictor_names_vif)
                # Need to find the corresponding term string in best_predictor_names_vif
                term_string_to_remove = None

                # Attempt to find the term string in the original list that corresponds to the VIF feature name
                # This improved matching tries to handle different formats
                for term_str in best_predictor_names_vif:
                     if term_to_remove_vif_name == term_str: # Direct match
                          term_string_to_remove = term_str
                          break
                     # Check for I() term match: VIF feature is 'var', term is 'I(var**power)'
                     match_i = re.search(r'I\((.*?)\*\*(.*?)\)', term_str)
                     if match_i and match_i.group(1).strip() == term_to_remove_vif_name:
                          term_string_to_remove = term_str
                          break
                     # Check for interaction term match: VIF feature is 'term1:term2', term is 'term1:term2' or 'term2:term1'
                     # VIF feature names for interactions are usually sorted alphabetically (e.g., 'age:smoker_yes')
                     if ':' in term_to_remove_vif_name and ':' in term_str:
                          parts_to_remove = sorted(term_to_remove_vif_name.split(':'))
                          parts_str = sorted(term_str.split(':'))
                          if parts_to_remove == parts_str:
                               term_string_to_remove = term_str
                               break
                     # Check for simple transformed names like log_var, var_sqrt, var_inv
                     if term_to_remove_vif_name == term_str: # Match simple transformed column names
                          term_string_to_remove = term_str
                          break


                if term_string_to_remove and term_string_to_remove in best_predictor_names_vif:
                    best_predictor_names_vif.remove(term_string_to_remove)
                    print(f"Removed '{term_string_to_remove}' with highest VIF {max_vif:.4f} > {vif_threshold}")

                else:
                    print(f"Warning: Could not find term '{term_to_remove_vif_name}' with highest VIF in the current predictor list for removal. Stopping to prevent infinite loop.")
                    # If we can't find the term to remove, it indicates an issue, stop.
                    # The last successfully fitted model is the best we got.
                    break # Exit the loop


        except Exception as e:
            print(f"Error fitting model with formula {current_formula}: {e}. Stopping stepwise selection.")
            # If an error occurs during fitting, the last successfully fitted model is the best we got.
            break # Exit the loop


    # --- After the loop finishes ---

    print("\nStepwise selection finished.")

    # Print the final formula found by stepwise selection
    print("\nFinal formula found by backward stepwise selection (VIF):")
    # Reconstruct the final formula from the best predictor names list
    final_formula_vif = f"{dependent_variable} ~ {' + '.join(best_predictor_names_vif)}" if best_predictor_names_vif else f"{dependent_variable} ~ 1"
    print(final_formula_vif)


    # Print the summary of the final GLM model if a valid model was successfully fitted
    if best_model_vif is not None:
         print("\nSummary of the final GLM model with the best formula (VIF):")
         print(best_model_vif.summary())
    else:
        print("\nCould not fit a valid final model with VIFs <= threshold.")
        print("Last attempted formula:", final_formula_vif)
        print("Check for potential issues with the data or predictor terms.")


else:
    print("Error: 'new_model_combined' or 'df_train_normalized' not found.")
--- CELL ---
# Checking for the best link function

import statsmodels.api as sm
from statsmodels.formula.api import glm
import pandas as pd
import numpy as np

if 'df_train_normalized' in locals() and df_train_normalized is not None and 'best_model_vif' in locals() and best_model_vif is not None:
    print("Testing different link functions for the GLM model on data_to_use_simple using BIC...")

    # Get the formula used for new_model_removed_simple
    model_formula = best_model_vif.model.formula
    print(f"Formula being used for link function tests: {model_formula}")

    # Define the link functions to test
    link_functions_to_test = {
        'Identity': sm.families.links.Identity(),
        'Log': sm.families.links.Log(),
        'Logit': sm.families.links.Logit(),
        'Probit': sm.families.links.Probit(),
        'CLogLog': sm.families.links.CLogLog(),
        'Opow': sm.families.links.InversePower(),
        'Pow': sm.families.links.Power(),
        'NegativeBinonial': sm.families.links.NegativeBinomial(),
        'LogLog': sm.families.links.LogLog()
        }

    model_bics = {}
    fitted_models = {}
    best_bic = np.inf
    best_link_function = None
    best_model = None

    for link_name, link_instance in link_functions_to_test.items():
        print(f"\nFitting model with {link_name} link function...")
        try:
            # Create a Gaussian family with the current link function
            current_family = sm.families.Gaussian(link=link_instance)

            # Fit the GLM model
            model = glm(formula=model_formula,
                        data=df_train_normalized,
                        family=current_family).fit(max_iter=1000) # Increased max_iter for convergence

            # Store AIC and BIC
            model_bics[link_name] = model.bic # Store BIC
            fitted_models[link_name] = model

            print(f"{link_name} link - AIC: {model.aic:.4f}, BIC: {model.bic:.4f}")

            # Check if this is the best model based on BIC
            if model.bic < best_bic: # Changed comparison back to AIC
                best_bic = model.bic
                best_link_function = link_name
                best_model = model # Store the best fitted model

        except Exception as e:
            print(f"Error fitting model with {link_name} link function: {e}")
            model_bics[link_name] = np.inf # Assign infinite BIC if fitting fails
            fitted_models[link_name] = None

    # --- Present the results ---
    print("\n--- Link Function Test Results (based on BIC) ---")

    # Report listing BIC of each model
    print("\nBIC for each tested link function:") # Changed report title
    bic_report = pd.DataFrame(list(model_bics.items()), columns=['Link Function', 'BIC']) # Changed to BIC report
    bic_report = bic_report.sort_values(by='BIC') # Sort by BIC
    display(bic_report)

    # Present the model with the best BIC
    if best_model is not None:
        print(f"\n--- Best Model (based on lowest BIC) ---") # Changed title
        print(f"Link Function: {best_link_function}")
        print(f"BIC: {best_bic:.4f}") # Display BIC
        print("\nSummary of the Best Model:")
        print(best_model.summary())

        # Store the best model for potential future use
        best_link_model_bic = best_model # Changed variable name
        best_link_model_name_bic = best_link_function # Changed variable name

    else:
        print("\nCould not fit any model successfully to determine the best link function based on BIC.") # Changed message
        best_link_model_bic = None
        best_link_model_name_bic = None

else:
    print("'data_for_individual_tests' not found.")
    best_link_model_bic = None
    best_link_model_name_bic = None
--- CELL ---
# Perform the Breusch-Pagan test for heteroscedasticity on the new model
# Test if the variance is constant among the sample

from statsmodels.stats.api import het_breuschpagan

# The Breusch-Pagan test requires the model residuals and the design matrix
# We can get these from the fitted model object (new_model)
if 'best_model' in locals() and best_model is not None:
    residuals = best_model.resid_pearson
    exog = best_model.model.exog

    # Perform the test
    bp_test = het_breuschpagan(residuals, exog)

    # The output of het_breuschpagan is a tuple:
    # lagrange multiplier statistic, p-value, F-statistic, F-statistic p-value
    lm_statistic, p_value, f_statistic, f_p_value = bp_test

    print(f"Breusch-Pagan test for heteroscedasticity on the new model:")
    print(f"  Lagrange Multiplier Statistic: {lm_statistic:.4f}")
    print(f"  p-value (Lagrange Multiplier): {p_value:.4f}")
    print(f"  F-statistic: {f_statistic:.4f}")
    print(f"  p-value (F-statistic): {f_p_value:.4f}")

    # Interpretation: A small p-value (typically < 0.05) indicates the presence of
    # heteroscedasticity.
    if p_value < 0.05:
        print("\nInterpretation: The p-value is less than 0.05, suggesting the presence of heteroscedasticity.")
    else:
        print("\nInterpretation: The p-value is greater than or equal to 0.05, suggesting no significant evidence of heteroscedasticity.")
else:
    print("The model 'new_model' was not found.")
--- CELL ---
# Fit the GLM model with heterocedasticity correction

model = glm(formula=model_formula,
            data=df_train_normalized,
            family=sm.families.Gaussian()).fit(cov_type='HC1',max_iter=1000) # Increased max_iter for convergence
print(model.summary())
--- CELL ---
# Checking for influential points using model and df_train_normalized

import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np

# Ensure best_model and df_train_normalized are available
if 'model' in locals() and model is not None and \
   'df_train_normalized' in locals() and df_train_normalized is not None:

    # Get the influence measures from the fitted model (model)
    # The influence measures are calculated using the GLMInfluence class for
    # GLM models
    try:
        influence = model.get_influence()

        # Get the different influence diagnostics
        # hat_matrix_diag: Diagonal of the Hat matrix (leverage)
        # resid_studentized: Studentized residuals
        # cook_distance: Cook's distance - Access as a method
        hat_values = influence.hat_matrix_diag
        studentized_residuals = influence.resid_studentized
        cooks_distance = influence.cooks_distance[0] # cooks_distance() returns a tuple
                                                 # (distance, p_value)

        # The indices of the observations used in the model fit are available
        # in the model's data attribute.
        # Access the row labels from the model's data
        model_indices = model.model.data.row_labels


        # Create the influence plot
        plt.figure(figsize=(10, 7))

        # Scatter plot of Studentized residuals vs Hat values
        # Marker size is proportional to Cook's distance
        # Use the influence measures directly for plotting points
        plt.scatter(hat_values, studentized_residuals, s=cooks_distance * 500, alpha=0.5)

        # Add labels
        plt.xlabel("Hat values (Leverage)")
        plt.ylabel("Studentized Residuals")
        plt.title("Influence Plot")

        # Add a horizontal line at y=0
        plt.axhline(0, color='gray', linestyle='--')

        # Add vertical lines for common Hat value thresholds (e.g., 2 * (p/n) or 3 * (p/n))
        # where p is the number of parameters and n is the number of observations
        p = model.df_model + 1 # Number of parameters (including intercept)
        # Use the number of observations in the model fit, not the full data size
        n = len(model_indices)
        hat_threshold1 = 2 * p / n
        hat_threshold2 = 3 * p / n
        plt.axvline(hat_threshold1, color='red', linestyle='--', label=f'Hat Threshold (2p/n): {hat_threshold1:.4f}')
        plt.axvline(hat_threshold2, color='purple', linestyle='--', label=f'Hat Threshold (3p/n): {hat_threshold2:.4f}')

        # Add horizontal lines for common Studentized residual thresholds
        # (e.g., |residual| > 2 or |residual| > 3)
        plt.axhline(2, color='green', linestyle='--', label='Studentized Residual Threshold (|res| > 2)')
        plt.axhline(-2, color='green', linestyle='--')
        plt.axhline(3, color='orange', linestyle='--', label='Studentized Residual Threshold (|res| > 3)')
        plt.axhline(-3, color='orange', linestyle='--')


        # Add legend and grid
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

        # Add annotations for potentially influential points (optional)
        # based on Cook's distance > a certain threshold (e.g., 4/(n-p-1))
        cooks_threshold = 4 / (n - p - 1) # Use n from the model fit
        # Identify influential points based on Cook's distance threshold
        influential_point_indices_in_model = np.where(cooks_distance > cooks_threshold)[0]

        # Annotate only a few of the most influential points to avoid clutter
        # Sort by Cook's distance and get the top N from the influential points
        num_annotations = 5 # Number of points to annotate
        # Get indices of top influential points in the model's results
        top_influential_indices_in_model_results = np.argsort(cooks_distance)[::-1][:num_annotations]

        print(f"\nPotentially influential points (Cook's distance > {cooks_threshold:.4f}):")

        # Iterate through the indices of the top influential points in the model's results
        for i in top_influential_indices_in_model_results:
             cook_d = cooks_distance[i]

             if cook_d > cooks_threshold:
                  # Get the original index of the data point using model_indices
                  original_data_index = model_indices[i]
                  hat_v = hat_values[i]
                  stud_res = studentized_residuals[i]


                  print(f" - Original Index: {original_data_index}, Cook's D: {cook_d:.4f}, Hat: {hat_v:.4f}, Stud. Res: {stud_res:.4f}")
                  # Add annotation to the plot using the plot coordinates (hat_v, stud_res)
                  # and the original data index as text
                  plt.annotate(original_data_index, (hat_v, stud_res), textcoords="offset points", xytext=(5,5), ha='left')


        plt.show()


    except Exception as e:
        print(f"Error calculating or plotting influence measures: {e}")


else:
    print("The model 'model' or data 'df_train_normalized' was not found.")
--- CELL ---
# Identifying potentially influential observations using diagnostics from model on df_train_normalized

import pandas as pd
import numpy as np
import statsmodels.api as sm # Required for model object if needed, although not directly used here

# Ensure model and df_train_normalized are available
if 'model' in locals() and model is not None and \
   'df_train_normalized' in locals() and df_train_normalized is not None:

    print("Identifying potentially influential data points using diagnostics from model on df_train_normalized...")

    # Get the influence measures from the model
    influence = model.get_influence()

    # Get the Studentized residuals and Hat values from this model
    studentized_residuals = influence.resid_studentized
    hat_values = influence.hat_matrix_diag

    # The indices of the observations used in the model fit are available
    # in the model's data attribute.
    model_indices = model.model.data.row_labels


    # Criteria thresholds (example values, you might adjust these)
    # You can use rules of thumb like 2*p/n or 3*p/n for Hat values, and |residual| > 2 or 3
    p = model.df_model + 1 # Number of parameters (including intercept)
    n = len(model_indices) # Number of observations in the model fit
    hat_threshold = 2 * p / n # Example Hat value threshold
    residual_threshold = 2 # Example Studentized Residual threshold

    print(f"Using Hat value threshold: {hat_threshold:.4f}")
    print(f"Using Studentized Residual threshold: {residual_threshold:.4f}")


    # 1. Identify indices (in the model fit results) based on Hat values (|Hat values| is just Hat values as they are non-negative)
    indices_in_model_by_hat_value = np.where(hat_values > hat_threshold)[0]
    print(f"Number of points in model fit with Hat value > {hat_threshold:.4f}: {len(indices_in_model_by_hat_value)}")

    # 2. Identify indices (in the model fit results) based on Studentized Residuals (|Studentized Residuals| > threshold)
    indices_in_model_by_residual = np.where(np.abs(studentized_residuals) > residual_threshold)[0]
    print(f"Number of points in model fit with |Studentized Residuals| > {residual_threshold:.4f}: {len(indices_in_model_by_residual)}")


    # 3. Combine the indices (in the model fit results) using the OR condition (Union)
    # Use np.union1d for sorted unique indices satisfying at least one condition
    potentially_influential_indices_in_model = np.union1d(indices_in_model_by_hat_value, indices_in_model_by_residual)

    print(f"\nTotal number of potentially influential points identified in model fit (meeting at least ONE criteria): {len(potentially_influential_indices_in_model)}")


    # 4. Retrieve the corresponding data points from df_train_normalized using the original indices
    if potentially_influential_indices_in_model.size > 0:
        # Get the original data indices corresponding to the influential points in the model fit
        original_data_indices_influential = model_indices[potentially_influential_indices_in_model]

        # Retrieve the rows from the original df_train_normalized DataFrame
        influential_data_points = df_train_normalized.loc[original_data_indices_influential]

        print("\nPotentially Influential Data Points:")
        display(influential_data_points)

    else:
        print("\nNo potentially influential data points identified based on the criteria.")


else:
    print("The model 'model' or data 'df_train_normalized' was not found.")
--- CELL ---
# Creating a new dataset by removing potentially influential observations

import pandas as pd
import numpy as np # Required for potential_influential_indices_in_model if needed

# Ensure data_for_individual_tests is available and potentially influential points were identified
# The influential points were identified based on indices in the model fit,
# and we need the original data indices.

if 'df_train_normalized' in locals() and df_train_normalized is not None and \
   'influential_data_points' in locals() and influential_data_points is not None: # Check for the DataFrame name

    print("Creating a new dataset by removing potentially influential rows from df_train_normalized...")

    # Get the indices of the potentially influential rows to drop
    indices_to_drop = influential_data_points.index

    # Create the new dataset by dropping these indices from df_train_normalized
    data_for_modeling_cleaned = df_train_normalized.drop(index=indices_to_drop)

    print(f"\nOriginal data_for_individual_tests shape: {df_train_normalized.shape}")
    print(f"New dataset shape after removing influential points: {data_for_modeling_cleaned.shape}")

    print("\nNew cleaned dataset 'data_for_modeling_cleaned' created.")
    # Display the first few rows of the new dataset to confirm
    print("\nFirst 5 rows of data_for_modeling_cleaned:")
    display(data_for_modeling_cleaned.head())


else:
    print("Required data ('df_train_normalized') or influential points ('influential_data_points' DataFrame) not found.")
    data_for_modeling_cleaned = None # Set to None if prerequisites are missing
--- CELL ---
model_formula
--- CELL ---
model = glm(formula=model_formula,
            data=data_for_modeling_cleaned,
            family=sm.families.Gaussian()).fit(voc_type='HC1', max_iter=1000)
print(model.summary())
--- CELL ---
# Performing backward stepwise selection of variables based on p-values (logic included directly)

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import glm # Still needed for GLM.from_formula
import re # Import regex for parsing term names
import patsy # Needed for formula parsing

# Define the initial model formula
# This formula is the starting point for the stepwise selection
model_formula = 'log_y ~ age:region_northwest + I(age_sqrt) + children:region_northwest + bmi:smoker_yes + age:sex_male + age:smoker_yes + children:region_southeast + I(bmi ** 3) + children:sex_male + smoker_yes:region_southeast + age:children + smoker_yes:region_southwest + region_southwest + I(children_sqrt) + sex_male:smoker_yes + bmi:sex_male + age:region_southeast + children:smoker_yes + smoker_yes:region_northwest + region_northwest + I(bmi_sqrt) + age:region_southwest + I(children ** 3)'

limiar_p = 0.05 # p-value threshold for removal, as specified earlier
max_iter = 50 # Safeguard for maximum iterations

if 'data_for_modeling_cleaned' in locals() and data_for_modeling_cleaned is not None:

    print("Starting backward stepwise selection based on p-values...")
    print(f"Using initial formula: {model_formula}")
    print(f"Using p-value threshold: {limiar_p}")


    # --- Stepwise Logic (re-implemented directly) ---

    # Get the variable response and initial predictor terms from the formula
    try:
        partes_formula = model_formula.split('~')
        if len(partes_formula) != 2:
            print("Error: Initial formula string is invalid.")
            model_p_value_stepwise_cleaned = None
            formula_final_pvalue_cleaned = None
        else:
            resposta = partes_formula[0].strip()
            termos_str_inicial = partes_formula[1].strip()

            # If the initial formula is just the response (e.g., 'y ~ 1'), no predictors to select
            if termos_str_inicial == '1':
                print("Initial formula contains only intercept. Stepwise selection not applicable.")
                formula_final_pvalue_cleaned = model_formula
                try:
                    model_p_value_stepwise_cleaned = glm(formula=formula_final_pvalue_cleaned, data=data_for_modeling_cleaned, family=sm.families.Gaussian()).fit(
                         maxiter=50,
                         tol=1e-5
                    )
                    print(f"Final formula: {formula_final_pvalue_cleaned}")
                    # print("\nSummary of the final GLM model:") # Will print summary at the end
                    # print(model_p_value_stepwise_cleaned.summary())

                except Exception as e:
                    print(f"Error fitting initial model (intercept only): {e}")
                    model_p_value_stepwise_cleaned = None

            else:
                # Use patsy to parse the initial formula and get the names of the terms
                try:
                    # Use patsy.dmatrix only with the predictor part of the formula
                    temp_design_matrix = patsy.dmatrix(termos_str_inicial, data_for_modeling_cleaned, return_type='dataframe')
                    nomes_design_matrix_inicial = list(temp_design_matrix.columns)

                    # The list of predictor names we will manage in the loop will be the names from the design matrix (excluding intercept)
                    # patsy.dmatrix on predictors only should not produce 'Intercept' or 'const' unless explicitly in formula
                    termos_atuais = [name for name in nomes_design_matrix_inicial if name != 'Intercept' and name != 'const']
                    print(f"Initial predictor names from design matrix: {termos_atuais}")


                except Exception as e:
                     print(f"Error parsing initial formula or creating design matrix with patsy: {e}")
                     # Fallback to simple split if patsy fails (less robust for I() and functions)
                     print("Attempting to parse formula with simple split (less robust)...")
                     termos_atuais = [termo.strip() for termo in termos_str_inicial.split('+')]
                     # Note: This simple split might not correctly handle complex terms like I() or functions
                     print(f"Initial predictor names from simple split: {termos_atuais}")


            iter_count = 0
            termos_anteriores = None # To detect loop
            best_model_stepwise = None # Store the best model found so far
            best_formula_stepwise = None # Store the formula for the best model

            # Loop principal for stepwise selection
            while iter_count < max_iter:
                iter_count += 1
                print(f"\n--- Step {iter_count} ---")

                # Construct the formula for the current iteration using the current list of term names
                # The names in termos_atuais are now expected to be the names as they appear in the design matrix.
                # patsy adds the intercept by default unless -1 is used.
                formula_atual = f"{resposta} ~ {' + '.join(termos_atuais)}" if termos_atuais else f"{resposta} ~ 1"
                print(f"Current formula: {formula_atual}")

                # Check for loop detection
                current_set_sorted = sorted(termos_atuais)
                if termos_anteriores is not None and current_set_sorted == sorted(termos_anteriores):
                     print("Loop detected: The set of predictors did not change in the last iteration. Stopping.")
                     break # Exit the loop if no change in terms

                termos_anteriores = termos_atuais.copy() # Store current terms for next iteration


                # If no predictors are left (only intercept in formula string), stop
                if not termos_atuais and formula_atual != f"{resposta} ~ 1":
                    # This condition checks if the list of terms is empty but the formula string is not just the intercept
                    # This indicates an issue in formula construction, but for robustness, check if no terms are left to remove.
                     print("No predictor terms remaining for selection.")
                     break # Exit the loop


                # 1. Fit the GLM model with the current formula
                try:
                    model = glm(formula=formula_atual,
                                data=data_for_modeling_cleaned, # Use the cleaned data
                                family=sm.families.Gaussian()).fit(
                        maxiter=50, # Max iterations for fitting each model
                        tol=1e-5, # Tolerance for fitting
                        cov_type='HC1' # Can cause issues, removed for robustness
                    )

                    # Store this model as the best so far in case we stop in the next iteration
                    best_model_stepwise = model
                    best_formula_stepwise = formula_atual # Store the formula


                    # 2. Check p-values (excluding intercept)
                    # pvalues names correspond to column names in the design matrix (exog)
                    pvals = model.pvalues.copy()
                    # Remove the intercept's p-value (usually named as 'Intercept' or 'const' by patsy)
                    if 'Intercept' in pvals:
                        pvals = pvals.drop('Intercept')
                    if 'const' in pvals:
                        pvals = pvals.drop('const')


                    if pvals.empty: # If no predictors remaining (besides intercept)
                        print("No predictor p-values remaining.")
                        break # Exit the loop


                    # 3. Identify variable for removal
                    # Find the predictor with the highest p-value above the threshold
                    max_pvalue = pvals.max()

                    if max_pvalue > limiar_p:
                        # The name of the variable to remove is the index in the pvalues Series
                        var_remover_nome_modelo = pvals.idxmax()

                        # Remove the term from the current termos_atuais list
                        # The names in termos_atuais are now the names from the design matrix,
                        # which should match the names in pvals.
                        if var_remover_nome_modelo in termos_atuais:
                            termos_atuais.remove(var_remover_nome_modelo)
                            print(f"Removed '{var_remover_nome_modelo}' (p={max_pvalue:.4f}) > {limiar_p}")
                        else:
                            print(f"Warning: Could not find term '{var_remover_nome_modelo}' with highest p-value ({max_pvalue:.4f}) in the current predictor list for removal. Stopping selection.")
                            # If cannot find the term to remove, stop the loop to avoid issues.
                            break

                    else:
                        print(f"No predictor remaining with p-value > {limiar_p}. Stopping.")
                        break # Exit the loop if no p-value > threshold

                except Exception as e:
                    print(f"Error fitting model at iteration {iter_count} with formula {formula_atual}: {e}. Stopping stepwise selection.")
                    # In case of an error during fitting, stop the loop.
                    break

            # --- After the loop finishes ---

            print("\n🔎 Stepwise selection process concluded.")

            # The final formula is the one from the last successful iteration
            formula_final_pvalue_cleaned = best_formula_stepwise
            model_p_value_stepwise_cleaned = best_model_stepwise

            print(f"📝 Final formula: {formula_final_pvalue_cleaned}")

            if model_p_value_stepwise_cleaned is not None:
                 print("\nSummary of the final GLM model:")
                 print(model_p_value_stepwise_cleaned.summary())
            else:
                 print("\nCould not fit a valid final model after stepwise selection.")
                 print("Last attempted formula:", formula_final_pvalue_cleaned)
                 print("Check for potential issues with the data or predictor terms.")


    except Exception as e:
         # Catch potential errors in initial formula parsing or setup
         print(f"Error during initial setup for p-value based stepwise selection: {e}")
         model_p_value_stepwise_cleaned = None
         formula_final_pvalue_cleaned = None


else:
    print("Error: Required data 'data_for_modeling_cleaned' not found.")
    model_p_value_stepwise_cleaned = None
    formula_final_pvalue_cleaned = None # Ensure variables are None if requirements are not met
--- CELL ---
# Displaying information for the final p-value stepwise model

if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None and \
   'formula_final_pvalue_cleaned' in locals() and isinstance(formula_final_pvalue_cleaned, str):

    # 1. Imprimir melhor modelo
    print("\n=== MELHOR MODELO APÓS STEPWISE (P-VALUE) ===")
    # Use the stored formula string
    print(f"Fórmula selecionada: {formula_final_pvalue_cleaned}")
    # Calculate BIC from the model object
    print(f"BIC: {model_p_value_stepwise_cleaned.bic:.2f}")
    # Get number of variables (excluding intercept) from the model parameters
    # The number of parameters includes the intercept, so subtract 1 if intercept is present
    num_variables = len(model_p_value_stepwise_cleaned.params)
    if 'Intercept' in model_p_value_stepwise_cleaned.params.index or 'const' in model_p_value_stepwise_cleaned.params.index:
        num_variables -= 1
    print(f"Número de variáveis: {num_variables}")

    # 2. Sumário detalhado
    print("\n=== SUMÁRIO ESTATÍSTICO ===")
    print(model_p_value_stepwise_cleaned.summary())

    # 3. Métricas adicionais (opcional)
    print("\n=== DIAGNÓSTICOS ===")
    # Calculate adjusted R-squared using deviance and null deviance
    # Ensure null_deviance is not zero to avoid division errors
    adjusted_r_squared = 1 - (model_p_value_stepwise_cleaned.deviance / model_p_value_stepwise_cleaned.null_deviance) if model_p_value_stepwise_cleaned.null_deviance != 0 else float('nan')
    print(f"R² ajustado: {adjusted_r_squared:.3f}")
    # Get Log-Likelihood from the model object
    print(f"Log-Likelihood: {model_p_value_stepwise_cleaned.llf:.2f}")
    # Get AIC and BIC from the model object
    print(f"AIC: {model_p_value_stepwise_cleaned.aic:.2f}")
    print(f"BIC: {model_p_value_stepwise_cleaned.bic:.2f}")

else:
    print("Error: The final p-value stepwise model or its formula is not available.")
--- CELL ---
# Making predictions using the final p-value stepwise model

# Ensure the model and data are available
# Assuming model_p_value_stepwise_cleaned is the fitted model
# Assuming data_for_modeling_cleaned is the DataFrame to make predictions on
if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None and \
   'data_for_modeling_cleaned' in locals() and data_for_modeling_cleaned is not None:

    print("Making predictions using model_p_value_stepwise_cleaned on data_for_modeling_cleaned...")

    try:
        # Use the .predict() method of the fitted model
        # The predict method automatically uses the formula and finds the necessary columns in the provided data
        predictions_p_value_cleaned = model_p_value_stepwise_cleaned.predict(data_for_modeling_cleaned)

        # Display the first few predictions
        print("\nFirst 5 predictions:")
        display(predictions_p_value_cleaned.head())

        # Store the predictions back into the DataFrame if needed (optional)
        # data_for_modeling_cleaned['predicted_log_y'] = predictions_p_value_cleaned # Uncomment if you want to add predictions as a new column

        print("\nPredictions generated successfully.")

    except Exception as e:
        print(f"Error during prediction: {e}")
        predictions_p_value_cleaned = None # Ensure variable is None if error occurs

else:
    print("Error: Required model 'model_p_value_stepwise_cleaned' or data 'data_for_modeling_cleaned' not found.")
    predictions_p_value_cleaned = None # Ensure variable is None if requirements not met
--- CELL ---
# Evaluating model performance using predictions and actual values

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

if 'predictions_p_value_cleaned' in locals() and predictions_p_value_cleaned is not None and \
   'data_for_modeling_cleaned' in locals() and data_for_modeling_cleaned is not None and \
   'log_y' in data_for_modeling_cleaned.columns:

    print("Calculating evaluation metrics...")

    try:
        # Get the actual values
        actual_values = data_for_modeling_cleaned['log_y']

        # Calculate R-squared
        r2 = r2_score(actual_values, predictions_p_value_cleaned)

        # Calculate RMSE (Root Mean Squared Error)
        # Need to handle potential negative MSE if inputs are weird, although unlikely with sklearn
        rmse = np.sqrt(mean_squared_error(actual_values, predictions_p_value_cleaned))

        # Calculate MAE (Mean Absolute Error)
        mae = mean_absolute_error(actual_values, predictions_p_value_cleaned)

        print("\n=== MODEL PERFORMANCE METRICS ===")
        print(f"R² (Coefficient of Determination): {r2:.4f}")
        print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
        print(f"MAE (Mean Absolute Error): {mae:.4f}")

        # Note: These metrics are calculated on data_for_modeling_cleaned (presumably training data).
        # For a realistic performance evaluation, calculate these metrics on the test dataset.
        print("\nNote: Metrics calculated on the dataset used for prediction (presumably training data).")
        print("Evaluate on the test dataset for a realistic performance assessment.")


    except Exception as e:
        print(f"Error calculating evaluation metrics: {e}")

else:
    print("Error: Predictions or actual values ('log_y' in data_for_modeling_cleaned) not found.")
--- CELL ---
# Creating specific transformed variables in the test dataset

import numpy as np
import pandas as pd # Ensure pandas is imported

if 'df_test_normalized' in locals() and df_test_normalized is not None:

    print("Creating specific transformed variables in df_test_normalized...")

    # Define the transformations based on user requirements
    # age_sqrt = age^1/2
    # children_sqrt = children^1/2
    # children_power_3 = children^3

    # Handle Zero Values for Root (Sqrt) Transformations in test set before applying them
    # Use the same epsilon as in training data creation (assuming it's needed/appropriate for test)
    epsilon = 1e-6 # Small value to avoid sqrt(0) issues if 0s exist and np.sqrt(0) is not desired (though np.sqrt(0) is 0)
    # Check original 'age' and 'children' columns for zeros before sqrt
    vars_to_check_zeros_for_sqrt = ['age', 'children']

    # Use a temporary copy for zero replacement if you want to keep original df_test_normalized clean before explicit creation
    # Or apply replacement directly if modifying df_test_normalized is acceptable before adding new columns
    # Let's apply replacement directly as these are input columns for the new transformed columns.
    print("Checking original 'age' and 'children' in test set for zero values before sqrt transformation...")
    for var in vars_to_check_zeros_for_sqrt:
         if var in df_test_normalized.columns:
              # Check if min is exactly 0 before replacing
              if df_test_normalized[var].min() == 0:
                   print(f"Replacing zero values in test column '{var}' with epsilon {epsilon} for sqrt transformation.")
                   df_test_normalized[var] = df_test_normalized[var].replace(0, epsilon)


    try:
        # Create age_sqrt
        if 'age' in df_test_normalized.columns:
             # Check for non-negative values before taking sqrt (normalized data should be >= 0)
             if df_test_normalized['age'].min() >= 0:
                  df_test_normalized['age_sqrt'] = np.sqrt(df_test_normalized['age'])
                  print("  - Created 'age_sqrt' in df_test_normalized")
             else:
                  print("Warning: Skipping creation of 'age_sqrt' due to negative values in original 'age' column in test set.")
        else:
             print("Warning: Original 'age' column not found in df_test_normalized. Skipping creation of 'age_sqrt'.")


        # Create children_sqrt
        if 'children' in df_test_normalized.columns:
             # Check for non-negative values before taking sqrt (normalized data should be >= 0)
             if df_test_normalized['children'].min() >= 0:
                  df_test_normalized['children_sqrt'] = np.sqrt(df_test_normalized['children'])
                  print("  - Created 'children_sqrt' in df_test_normalized")
             else:
                  print("Warning: Skipping creation of 'children_sqrt' due to negative values in original 'children' column in test set.")
        else:
             print("Warning: Original 'children' column not found in df_test_normalized. Skipping creation of 'children_sqrt'.")


        # Create children_power_3
        if 'children' in df_test_normalized.columns:
             df_test_normalized['children_power_3'] = df_test_normalized['children'] ** 3
             print("  - Created 'children_power_3' in df_test_normalized")
        else:
             print("Warning: Original 'children' column not found in df_test_normalized. Skipping creation of 'children_power_3'.")


        print("\nSpecific transformed variables created successfully in df_test_normalized.")
        # Display the first few rows with the new columns to confirm
        # display(df_test_normalized.head())


    except Exception as e:
        print(f"Error creating transformed variables: {e}")


else:
    print("Error: Test data 'df_test_normalized' not found.")
--- CELL ---
df_test_normalized.head()
--- CELL ---
# Making predictions on the prepared test dataset

# Ensure the model and the prepared test data are available
# Assuming model_p_value_stepwise_cleaned is the fitted model
# Assuming df_test_for_prediction is the prepared test DataFrame with necessary variables
if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None and \
   'df_test_normalized' in locals() and df_test_normalized is not None:

    print("Making predictions using model_p_value_stepwise_cleaned on the prepared test dataset (df_test_normilized)...")

    try:
        # Use the .predict() method of the fitted model
        # This uses the formula and finds the necessary columns in df_test_for_prediction
        predictions_test_only = model_p_value_stepwise_cleaned.predict(df_test_normalized)

        # Display the first few predictions
        print("\nFirst 5 predictions on test set:")
        display(predictions_test_only.head())

        # Store the predictions in a variable for later use (e.g., evaluation)
        # predictions_test_only is now available

        print("\nPredictions generated successfully on test set.")

    except Exception as e:
        print(f"Error during prediction on test set: {e}")
        predictions_test_only = None # Ensure variable is None if error occurs

else:
    print("Error: Required model 'model_p_value_stepwise_cleaned' or prepared test data 'df_test_normalized' not found.")
    predictions_test_only = None # Ensure variable is None if requirements not met
--- CELL ---
# Calculating model performance metrics on the test dataset

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import pandas as pd # Ensure pandas is imported

if 'predictions_test_only' in locals() and predictions_test_only is not None and \
   ('df_test_normalized' in locals() and df_test_normalized is not None and 'log_y' in df_test_normalized.columns):

    print("Calculating evaluation metrics on the test dataset...")

    try:
        # Get the actual values from the test set
        # Prefer df_test_for_prediction if available as it was used for predictions
        if 'df_test_normalized' in locals() and df_test_normalized is not None and 'log_y' in df_test_normalized.columns:
             actual_values_test = df_test_normalized['log_y']
        else:
             raise ValueError("Test data with 'log_y' not found.")


        # Ensure the actual and predicted values align (e.g., same index)
        if not actual_values_test.index.equals(predictions_test_only.index):
             print("Warning: Index mismatch between actual test values and predictions. Aligning index.")
             predictions_test_only = predictions_test_only.reindex(actual_values_test.index)
             # Handle potential NaNs introduced by reindexing if indices were truly different
             # For evaluation, usually drop NaNs if they occur due to index mismatch
             combined = pd.DataFrame({'actual': actual_values_test, 'predicted': predictions_test_only}).dropna()
             actual_values_test_eval = combined['actual']
             predictions_test_only_eval = combined['predicted']
             print(f"Using {len(actual_values_test_eval)} samples for evaluation after index alignment and dropping NaNs.")
        else:
             actual_values_test_eval = actual_values_test
             predictions_test_only_eval = predictions_test_only


        if len(actual_values_test_eval) > 0: # Ensure there are samples left to evaluate
            # Calculate R-squared on the test set
            r2_test = r2_score(actual_values_test_eval, predictions_test_only_eval)

            # Calculate RMSE (Root Mean Squared Error) on the test set
            rmse_test = np.sqrt(mean_squared_error(actual_values_test_eval, predictions_test_only_eval))

            # Calculate MAE (Mean Absolute Error) on the test set
            mae_test = mean_absolute_error(actual_values_test_eval, predictions_test_only_eval)

            print("\n=== MODEL PERFORMANCE METRICS (TEST SET) ===")
            print(f"Model: p-value stepwise model")
            print(f"R² (Coefficient of Determination): {r2_test:.4f}")
            print(f"RMSE (Root Mean Squared Error): {rmse_test:.4f}")
            print(f"MAE (Mean Absolute Error): {mae_test:.4f}")
        else:
            print("\nCould not calculate evaluation metrics: No valid samples remaining after handling NaNs/Infs.")


    except Exception as e:
        print(f"Error calculating evaluation metrics on test set: {e}")

else:
    print("Error: Required predictions on test set ('predictions_test_only') or test data ('df_test_normalized' with 'log_y') not found.")
--- CELL ---
# Comparing model performance metrics between training and test sets

import pandas as pd

if 'r2' in locals() and 'rmse' in locals() and 'mae' in locals() and \
   'r2_test' in locals() and 'rmse_test' in locals() and 'mae_test' in locals():

    print("Creating comparison table for training and test set metrics...")

    # Create a dictionary to hold the data for the table
    data = {
        'Métrica': ['R²', 'RMSE', 'MAE'],
        'Treino': [r2, rmse, mae],
        'Teste': [r2_test, rmse_test, mae_test]
    }

    # Create a pandas DataFrame from the dictionary
    comparison_table = pd.DataFrame(data)

    # Set 'Métrica' column as the index for cleaner display (optional)
    # comparison_table = comparison_table.set_index('Métrica')

    print("\n=== COMPARATIVO DE INDICADORES (TREINO vs TESTE) ===")
    # Display the comparison table
    display(comparison_table)

else:
    print("Error: Performance metrics for training and/or test sets not found.")
--- CELL ---
# Let´s trying another dataset, first we look our dataset for test

df_test_normalized.head()
--- CELL ---
# Importando os dados extras
import pandas as pd
import numpy as np
import os

# Caminho para o arquivo data_extra.csv
csv_extra_file_path = 'data_extra.csv'

# Carregar os dados em um DataFrame pandas
try:
    df_data_extra = pd.read_csv(csv_extra_file_path)

    # Exibir as primeiras linhas do DataFrame
    print("Dados extras importados:")
    display(df_data_extra.head())

except FileNotFoundError:
    print(f"Erro: O arquivo '{csv_extra_file_path}' não foi encontrado.")
    print("Por favor, certifique-se de que 'data_extra.csv' foi carregado para o diretório de arquivos do Colab.")
    df_data_extra = None # Definir df_data_extra como None se o arquivo não for encontrado
--- CELL ---
# Normalizando as variáveis não binárias em df_data_extra usando os valores min e max do conjunto de treino

# Certificar-se de que df_data_extra está disponível e que os valores min_train e max_train foram calculados anteriormente
if 'df_data_extra' in locals() and df_data_extra is not None and \
   'min_train' in locals() and min_train is not None and \
   'max_train' in locals() and max_train is not None and \
   'non_binary_cols' in locals() and non_binary_cols is not None: # Reutilizar a lista de colunas não binárias

    print("Normalizando df_data_extra...")

    # Criar uma cópia para armazenar os dados normalizados
    df_data_extra_normalized = df_data_extra.copy()

    # Aplicar a normalização Min-Max para as colunas não binárias
    for col in non_binary_cols:
        if col in df_data_extra_normalized.columns:
            # Aplicar a fórmula de normalização: (x - min) / (max - min)
            # Usar os valores min_train e max_train do conjunto de treino
            df_data_extra_normalized[col] = (df_data_extra_normalized[col] - min_train[col]) / (max_train[col] - min_train[col])
        else:
            print(f"Aviso: Coluna '{col}' não encontrada em df_data_extra para normalização.")


    print("\nDados extras normalizados (primeiras 5 linhas):")
    display(df_data_extra_normalized.head())

else:
    print("Erro: Dados necessários (df_data_extra, min_train, max_train ou non_binary_cols) não encontrados.")
    print("Por favor, certifique-se de que as células anteriores que carregam dados extras e calculam min/max foram executadas com sucesso.")
    df_data_extra_normalized = None # Definir como None se os pré-requisitos não forem atendidos
--- CELL ---
# Criando variáveis transformadas específicas em df_data_extra_normalized

import numpy as np
import pandas as pd # Garantir que pandas está importado

# Certificar-se de que os dados extras normalizados estão disponíveis
if 'df_data_extra_normalized' in locals() and df_data_extra_normalized is not None:

    print("Criando variáveis transformadas específicas em df_data_extra_normalized...")

    # Definir as transformações necessárias com base no modelo final
    # age_sqrt = age^1/2
    # children_sqrt = children^1/2
    # children_power_3 = children^3
    # Outras transformações e interações presentes na fórmula do modelo final

    # Reutilizar a fórmula do modelo final que foi determinada anteriormente
    # Assumindo que 'formula_final_pvalue_cleaned' contém a fórmula correta
    if 'formula_final_pvalue_cleaned' in locals() and isinstance(formula_final_pvalue_cleaned, str):
         # Precisamos garantir que todas as variáveis (originais e transformadas/interações)
         # presentes na fórmula existam em df_data_extra_normalized.
         # Patsy (usado por statsmodels formula API) tentará criar as colunas de interação
         # se as colunas base existirem. Precisamos criar explicitamente as colunas
         # para as transformações univariadas (sqrt, power, etc.) se elas estiverem na fórmula.

         # Extrair nomes de variáveis transformadas univariadas da fórmula
         # Procurar por termos como I(var**power), log_var, var_sqrt, var_inv
         import re
         transformed_terms_needed = []
         # Regex para capturar termos de transformação univariada na fórmula
         # Isso pode precisar ser ajustado dependendo de como os termos foram nomeados/representados na fórmula
         # Exemplo: I(var**power), nome_transformado_var
         matches = re.findall(r'I\((.*?)\)', formula_final_pvalue_cleaned)
         transformed_terms_needed.extend([m.strip() for m in matches])

         # Adicionar termos nomeados diretamente se não forem variáveis originais
         # Isso é mais complexo e pode exigir uma análise mais detalhada da fórmula
         # Por enquanto, vamos focar nas transformações explícitas que sabemos que foram usadas:
         # age_sqrt, children_sqrt, children_power_3
         # Se houver outros termos transformados univariados na fórmula final, eles precisarão ser adicionados aqui.
         # Pela análise anterior, sabemos que 'I(age_sqrt)', 'I(children_sqrt)', 'I(children ** 3)'
         # e outros termos I() ou nomeados como log_, _sqrt, _inv podem estar na fórmula.
         # Vamos criar as colunas para as transformações univariadas que identificamos como significativas anteriormente
         # e que estão na fórmula final.

         # Lista de transformações univariadas significativas que podem precisar de colunas explícitas
         # (baseado na análise anterior e na fórmula final)
         transformations_to_create = {
             'age_sqrt': lambda x: np.sqrt(x),
             'children_sqrt': lambda x: np.sqrt(x),
             'children_power_3': lambda x: x ** 3,
             # Adicione outras transformações univariadas presentes na formula_final_pvalue_cleaned aqui se necessário
             # Ex: 'log_age': lambda x: np.log(x),
             # 'I(age**2)': lambda x: x**2, # Para termos I(), crie a coluna com um nome simples e use I() na fórmula
             # 'age_sq': lambda x: x**2, # Se a coluna foi nomeada assim
         }

         # Handle Zero Values for Log and Root Transformations (if not already done during normalization)
         # Assuming normalization already handled this with epsilon for 'age' and 'children'
         # If other variables need log/sqrt/inverse and have zeros, handle them here before applying the transformation

         # Criar as colunas transformadas no DataFrame de dados extras normalizados
         for col_name, transform_func in transformations_to_create.items():
              # Extrair o nome da variável original da qual a transformação é derivada
              # Isso depende da convenção de nomenclatura (ex: 'age_sqrt' -> 'age')
              original_var_name = col_name.split('_')[0] # Exemplo simples, pode precisar de ajuste

              # Verificar se a variável original existe e se a coluna transformada ainda não existe
              if original_var_name in df_data_extra_normalized.columns and col_name not in df_data_extra_normalized.columns:
                   try:
                       # Aplicar a transformação
                       df_data_extra_normalized[col_name] = transform_func(df_data_extra_normalized[original_var_name])
                       print(f"  - Coluna '{col_name}' criada para '{original_var_name}' em df_data_extra_normalized")

                       # Verificar por NaNs ou Infs após a transformação
                       if df_data_extra_normalized[col_name].isnull().values.any() or np.isinf(df_data_extra_normalized[col_name].values).any():
                            print(f"  - Aviso: Coluna '{col_name}' contém NaN ou Inf após a transformação. Isso pode causar problemas na predição.")


                   except Exception as e:
                       print(f"Erro ao criar a coluna transformada '{col_name}': {e}. Pulando.")
              elif col_name in df_data_extra_normalized.columns:
                   print(f"  - Coluna '{col_name}' já existe em df_data_extra_normalized. Pulando criação.")
              else:
                   print(f"  - Aviso: Variável original '{original_var_name}' para a transformação '{col_name}' não encontrada em df_data_extra_normalized. Pulando criação.")


         print("\nCriação de variáveis transformadas concluída em df_data_extra_normalized.")
         # Exibir as primeiras linhas com as novas colunas para confirmar
         # display(df_data_extra_normalized.head())


    else:
         print("Erro: A fórmula do modelo final ('formula_final_pvalue_cleaned') não foi encontrada ou não é uma string válida.")
         print("Por favor, certifique-se de que a célula de seleção stepwise por p-valor foi executada com sucesso.")
         # Não é possível prosseguir sem a fórmula do modelo
         df_data_extra_normalized = None # Definir como None para impedir a próxima etapa

else:
    print("Erro: Dados extras normalizados ('df_data_extra_normalized') não encontrados.")
    print("Por favor, certifique-se de que a célula de normalização de dados extras foi executada com sucesso.")
    df_data_extra_normalized = None # Definir como None se os pré-requisitos não forem atendidos
--- CELL ---
# Fazendo predições no dataset de dados extras preparado

# Certificar-se de que o modelo final e os dados extras preparados estão disponíveis
# Assumindo que 'model_p_value_stepwise_cleaned' é o modelo ajustado
# Assumindo que 'df_data_extra_normalized' é o DataFrame de dados extras preparado com as variáveis necessárias
if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None and \
   'df_data_extra_normalized' in locals() and df_data_extra_normalized is not None:

    print("Fazendo predições usando model_p_value_stepwise_cleaned em df_data_extra_normalized...")

    try:
        # Usar o método .predict() do modelo ajustado
        # Isso usa automaticamente a fórmula e encontra as colunas necessárias no DataFrame fornecido
        predictions_data_extra = model_p_value_stepwise_cleaned.predict(df_data_extra_normalized)

        # As predições estão na escala logarítmica (log_y). Para obter as predições na escala original (charges),
        # precisamos aplicar a transformação inversa (exponencial, np.exp()).
        predictions_data_extra_original_scale = np.exp(predictions_data_extra)


        print("\nPredições de log_y para os dados extras:")
        display(predictions_data_extra)

        print("\nPredições de charges (escala original) para os dados extras:")
        display(predictions_data_extra_original_scale)


        print("\nPredições geradas com sucesso para os dados extras.")

    except Exception as e:
        print(f"Erro durante a predição nos dados extras: {e}")
        predictions_data_extra = None # Garantir que a variável seja None em caso de erro
        predictions_data_extra_original_scale = None # Garantir que a variável seja None em caso de erro

else:
    print("Erro: Modelo 'model_p_value_stepwise_cleaned' ou dados extras preparados 'df_data_extra_normalized' não encontrados.")
    print("Por favor, certifique-se de que o modelo final e os dados extras foram preparados com sucesso nas células anteriores.")
    predictions_data_extra = None # Garantir que a variável seja None se os pré-requisitos não forem atendidos
    predictions_data_extra_original_scale = None # Garantir que a variável seja None se os pré-requisitos não forem atendidos
--- CELL ---
# Gerando intervalos de confiança de 95% para as predições nos dados extras

import statsmodels.api as sm
import numpy as np
import pandas as pd

# Certificar-se de que o modelo final e os dados extras preparados estão disponíveis
# Assumindo que 'model_p_value_stepwise_cleaned' é o modelo ajustado
# Assumindo que 'df_data_extra_normalized' é o DataFrame de dados extras preparado
if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None and \
   'df_data_extra_normalized' in locals() and df_data_extra_normalized is not None:

    print("Gerando intervalos de confiança de 95% para as predições nos dados extras...")

    try:
        # Usar o método get_prediction() do modelo ajustado para obter resultados de predição
        # Inclui predições, erros padrão e intervalos de confiança
        predictions_results = model_p_value_stepwise_cleaned.get_prediction(df_data_extra_normalized)

        # Obter os intervalos de confiança de 95% (na escala logarítmica de log_y)
        # alpha=0.05 para intervalo de confiança de 95% (1 - alpha)
        confidence_intervals_log_scale = predictions_results.conf_int(alpha=0.05)

        print("\nIntervalos de confiança de 95% para log_y:")
        display(confidence_intervals_log_scale)

        # Para obter os intervalos de confiança na escala original (charges),
        # precisamos aplicar a transformação inversa (exponencial, np.exp()) nos limites do intervalo logarítmico.
        confidence_intervals_original_scale = np.exp(confidence_intervals_log_scale)

        print("\nIntervalos de confiança de 95% para charges (escala original):")
        display(confidence_intervals_original_scale)

        print("\nIntervalos de confiança gerados com sucesso.")

    except Exception as e:
        print(f"Erro ao gerar intervalos de confiança: {e}")
        confidence_intervals_log_scale = None
        confidence_intervals_original_scale = None

else:
    print("Erro: Modelo 'model_p_value_stepwise_cleaned' ou dados extras preparados 'df_data_extra_normalized' não encontrados.")
    print("Por favor, certifique-se de que o modelo final e os dados extras foram preparados com sucesso nas células anteriores.")
    confidence_intervals_log_scale = None
    confidence_intervals_original_scale = None
--- CELL ---
# Apresentando predições e intervalos de confiança em formato de tabela

import pandas as pd
import numpy as np # Necessário para np.exp se for do log_y para charges

# Certificar-se de que as predições e intervalos de confiança na escala original estão disponíveis
# Assumindo que 'predictions_data_extra_original_scale' e 'confidence_intervals_original_scale' estão definidos
if 'predictions_data_extra_original_scale' in locals() and predictions_data_extra_original_scale is not None and \
   'confidence_intervals_original_scale' in locals() and confidence_intervals_original_scale is not None and \
   'df_data_extra' in locals() and df_data_extra is not None: # Incluir os dados originais para referência


    print("Criando tabela de resultados para os dados extras...")

    try:
        # Criar um DataFrame com as predições e intervalos de confiança
        # As predições são uma Series, os intervalos de confiança são um array numpy (n_samples, 2)
        # O índice das predições deve corresponder ao índice dos dados extras originais

        # Criar o DataFrame de resultados
        results_table = pd.DataFrame({
            'Predicao_Charges': predictions_data_extra_original_scale,
            'Intervalo_Confianca_95%_Inferior': confidence_intervals_original_scale[:, 0], # Primeira coluna do array
            'Intervalo_Confianca_95%_Superior': confidence_intervals_original_scale[:, 1]  # Segunda coluna do array
        })

        # Aplicar formatação para remover casas decimais e adicionar separador de milhar
        # Use .map() com uma função de formatação lambda ou .applymap() para aplicar a formatação
        # diretamente aos valores numéricos nas colunas relevantes.
        # Formato: '{:,.0f}' -> , para separador de milhar, .0f para 0 casas decimais float
        format_mapping = {
            'Predicao_Charges': '{:,.0f}'.format,
            'Intervalo_Confianca_95%_Inferior': '{:,.0f}'.format,
            'Intervalo_Confianca_95%_Superior': '{:,.0f}'.format
        }

        # Aplicar a formatação. Note que isso converte os dados para strings para exibição.
        results_table_formatted = results_table.copy() # Crie uma cópia para não modificar os dados originais
        for col, fmt in format_mapping.items():
            # Verifique se a coluna existe antes de tentar formatar
            if col in results_table_formatted.columns:
                results_table_formatted[col] = results_table_formatted[col].map(fmt)


        print("\n=== RESULTADOS PARA DADOS EXTRAS (95% DE CONFIANÇA) ===")
        display(results_table_formatted)

        print("\nTabela de resultados criada com sucesso.")

    except Exception as e:
        print(f"Erro ao criar a tabela de resultados: {e}")

else:
    print("Erro: Predições ('predictions_data_extra_original_scale'), intervalos de confiança ('confidence_intervals_original_scale') ou dados extras originais ('df_data_extra') não encontrados.")
    print("Por favor, certifique-se de que as células anteriores de predição e cálculo de intervalos de confiança foram executadas com sucesso.")
--- CELL ---
# Calculando o intervalo de confiança para a média de log_y nos dados extras
# usando a fórmula Xmedia +- Z*(sigma/Raiz(n)) para fins comparativos

import numpy as np
import pandas as pd
from scipy.stats import norm # Importar distribuição normal (Z)

# Certificar-se de que os dados extras normalizados e o dataset de treino estão disponíveis
# Assumindo que 'df_data_extra_normalized' é o DataFrame de dados extras preparado
# Assumindo que 'df_train_normalized' contém os dados de treino (incluindo 'log_y')
if 'df_data_extra_normalized' in locals() and df_data_extra_normalized is not None and \
   'df_train_normalized' in locals() and df_train_normalized is not None and \
   'log_y' in df_train_normalized.columns:

    print("Calculando intervalo de confiança para a média de log_y nos dados extras usando a fórmula Xmedia +- Z*(sigma/Raiz(n))...")

    try:
        # 1. Estimar a média (Xmedia) dos valores de log_y nos dados extras.
        # Como estamos aplicando a fórmula a cada ponto individual nos dados extras,
        # a 'média' para cada ponto é apenas o seu próprio valor predito de log_y.
        # Vamos usar as predições de log_y que calculamos anteriormente.
        # Assumindo que 'predictions_data_extra' contém as predições de log_y para os dados extras.
        if 'predictions_data_extra' in locals() and predictions_data_extra is not None:
             x_mean_extra = predictions_data_extra
        else:
             # Recalcular as predições de log_y se não estiverem disponíveis
             print("Variável 'predictions_data_extra' não encontrada. Recalculando predições de log_y...")
             if 'model_p_value_stepwise_cleaned' in locals() and model_p_value_stepwise_cleaned is not None:
                  x_mean_extra = model_p_value_stepwise_cleaned.predict(df_data_extra_normalized)
             else:
                  raise ValueError("Modelo ou predições de log_y não disponíveis.")


        # 2. Estimar o desvio padrão da população (sigma) usando o desvio padrão da amostra de treino (log_y).
        sigma_estimated = df_train_normalized['log_y'].std()
        print(f"Desvio padrão estimado (sigma) da amostra de treino (log_y): {sigma_estimated:.4f}")

        # 3. Determinar o tamanho da amostra (n) para cada ponto nos dados extras.
        # Como estamos calculando um CI para cada ponto individual, n=1 para cada observação nos dados extras.
       
        # Vamos usar n=1 para cada observação extra e Z * sigma.
        # Alternativamente, ao usar n do treino para o termo de erro padrão,
        # seria sigma / sqrt(n_train). 
        
        n_extra = 1 # len('df_train_normalized')

        # 4. Obter o valor crítico Z para 95% de confiança.
        # Para 95% de confiança bilateral, alfa = 0.05. Alfa/2 = 0.025.
        # O Z para 1 - alfa/2 = 0.025 é norm.ppf(0.95).
        confidence_level = 0.95
        alpha = 1 - confidence_level
        z_critical = norm.ppf(1 - alpha / 2)
        print(f"Valor crítico Z para {confidence_level*100:.0f}% de confiança: {z_critical:.4f}")

        # 5. Calcular o intervalo de confiança para a média de log_y
        # Usando a interpretação Xmedia +- Z * sigma (n=1 para cada ponto extra)
        margin_of_error = z_critical * sigma_estimated / np.sqrt(n_extra) # Raiz(1) = 1
        ci_mean_log_lower_alt = x_mean_extra - margin_of_error
        ci_mean_log_upper_alt = x_mean_extra + margin_of_error

        # Combinar os limites em um DataFrame
        confidence_intervals_mean_log_scale_alt = pd.DataFrame({
             'Predicao_Media_log_y_Alt': x_mean_extra, # Incluir a predição da média log_y
             'CI_Mean_log_y_Inferior_Alt': ci_mean_log_lower_alt,
             'CI_Mean_log_y_Superior_Alt': ci_mean_log_upper_alt
        })


        # Para obter os intervalos de confiança da média na escala original (charges),
        # aplicamos a transformação inversa (exponencial, np.exp()) nos limites logarítmicos.
        confidence_intervals_mean_original_scale_alt = np.exp(confidence_intervals_mean_log_scale_alt)

        # Criar e apresentar a tabela formatada para a fórmula alternativa (Z*sigma)
        print("\nIntervalo de confiança de 95% para a MÉDIA de charges (Escala Original, Fórmula Alternativa - Z*sigma):")
        # Criar um DataFrame com a média predita e os intervalos de confiança
        results_table_mean_ci_alt = pd.DataFrame({
            'Predicao_Media_Charges': confidence_intervals_mean_original_scale_alt['Predicao_Media_log_y_Alt'], # Média predita na escala original
            'Intervalo_Confianca_Media_95%_Inferior_Alt': confidence_intervals_mean_original_scale_alt['CI_Mean_log_y_Inferior_Alt'],
            'Intervalo_Confianca_Media_95%_Superior_Alt': confidence_intervals_mean_original_scale_alt['CI_Mean_log_y_Superior_Alt']
        })

        # Aplicar formatação
        format_mapping_mean_ci_alt = {
            'Predicao_Media_Charges': '{:,.0f}'.format,
            'Intervalo_Confianca_Media_95%_Inferior_Alt': '{:,.0f}'.format,
            'Intervalo_Confianca_Media_95%_Superior_Alt': '{:,.0f}'.format
        }

        results_table_mean_ci_alt_formatted = results_table_mean_ci_alt.copy()
        for col, fmt in format_mapping_mean_ci_alt.items():
            if col in results_table_mean_ci_alt_formatted.columns:
                results_table_mean_ci_alt_formatted[col] = results_table_mean_ci_alt_formatted[col].map(fmt)

        display(results_table_mean_ci_alt_formatted)


        # --- Opcional: Calcular usando n do treino para comparação ---
        # Isso calcula o CI da média de um *grupo* de observações do tamanho do treino,
        # mas aplicado a cada ponto extra. O intervalo será o mesmo para todos.
        n_train = len(df_train_normalized)
        margin_of_error_train_n = z_critical * (sigma_estimated / np.sqrt(n_train))
        ci_mean_log_lower_train_n = x_mean_extra - margin_of_error_train_n # Ainda subtrai/soma da predição individual
        ci_mean_log_upper_train_n = x_mean_extra + margin_of_error_train_n

        confidence_intervals_mean_log_scale_train_n = pd.DataFrame({
             'Predicao_Media_log_y_Alt_Ntrain': x_mean_extra, # Incluir a predição da média log_y
             'CI_Mean_log_y_Inferior_Alt_Ntrain': ci_mean_log_lower_train_n,
             'CI_Mean_log_y_Superior_Alt_Ntrain': ci_mean_log_upper_train_n
        })


        confidence_intervals_mean_original_scale_train_n = np.exp(confidence_intervals_mean_log_scale_train_n)
        print(f"\nIntervalo de confiança de 95% para a MÉDIA de charges (Escala Original, Fórmula Alternativa - Z*sigma/sqrt(N_treino)):")
        # Criar um DataFrame com a média predita e os intervalos de confiança
        results_table_mean_ci_alt_ntrain = pd.DataFrame({
            'Predicao_Media_Charges': confidence_intervals_mean_original_scale_train_n['Predicao_Media_log_y_Alt_Ntrain'], # Média predita na escala original
            'Intervalo_Confianca_Media_95%_Inferior_Alt_Ntrain': confidence_intervals_mean_original_scale_train_n['CI_Mean_log_y_Inferior_Alt_Ntrain'],
            'Intervalo_Confianca_Media_95%_Superior_Alt_Ntrain': confidence_intervals_mean_original_scale_train_n['CI_Mean_log_y_Superior_Alt_Ntrain']
        })

        # Aplicar formatação
        format_mapping_mean_ci_alt_ntrain = {
            'Predicao_Media_Charges': '{:,.0f}'.format,
            'Intervalo_Confianca_Media_95%_Inferior_Alt_Ntrain': '{:,.0f}'.format,
            'Intervalo_Confianca_Media_95%_Superior_Alt_Ntrain': '{:,.0f}'.format
        }

        results_table_mean_ci_alt_ntrain_formatted = results_table_mean_ci_alt_ntrain.copy()
        for col, fmt in format_mapping_mean_ci_alt_ntrain.items():
            if col in results_table_mean_ci_alt_ntrain_formatted.columns:
                results_table_mean_ci_alt_ntrain_formatted[col] = results_table_mean_ci_alt_ntrain_formatted[col].map(fmt)

        display(results_table_mean_ci_alt_ntrain_formatted)


        print("\nCálculo de intervalos de confiança usando a fórmula alternativa concluído.")

    except Exception as e:
        print(f"Erro ao calcular intervalo de confiança usando a fórmula alternativa: {e}")
        confidence_intervals_mean_log_scale_alt = None
        confidence_intervals_mean_original_scale_alt = None
        confidence_intervals_mean_log_scale_train_n = None
        confidence_intervals_mean_original_scale_train_n = None

else:
    print("Erro: Dados necessários (df_data_extra_normalized ou df_train_normalized com 'log_y') não encontrados.")
    print("Por favor, certifique-se de que as células anteriores foram executadas com sucesso.")
    confidence_intervals_mean_log_scale_alt = None
    confidence_intervals_mean_original_scale_alt = None
    confidence_intervals_mean_log_scale_train_n = None
    confidence_intervals_mean_original_scale_train_n = None
