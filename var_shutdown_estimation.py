
# VAR FOR GOVERNMENT SHUTDOWN GDP SHOCK ESTIMATION
# Python implementation template using statsmodels

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.vecm import VAR
from statsmodels.tsa.stattools import adfuller
from fredapi import Fred
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA COLLECTION
# ============================================================================

def get_fred_data():
    '''Fetch quarterly data from FRED'''

    # Set your FRED API key (get free at stlouisfed.org)
    fred = Fred(api_key='YOUR_API_KEY')

    # Collect quarterly data 2000-2025
    # Federal government employment (monthly, aggregate to quarterly)
    gov_emp_monthly = fred.get_series('USGOVT')  # Monthly data

    # Real GDP (already quarterly)
    gdp = fred.get_series('GDPC1')  # Real GDP, quarterly

    # Aggregate monthly employment to quarterly (average)
    gov_emp_quarterly = gov_emp_monthly.resample('Q').mean()

    # Align dates
    gdp_quarterly = gdp.resample('Q').last()  # Or use existing quarterly data

    # Log differences for stationarity
    log_emp = np.log(gov_emp_quarterly)
    log_gdp = np.log(gdp_quarterly)

    d_log_emp = log_emp.diff().dropna()
    d_log_gdp = log_gdp.diff().dropna()

    return d_log_emp, d_log_gdp, log_emp, log_gdp


def create_data_manually():
    '''If FRED access limited: construct minimal dataset'''

    # Placeholder for manual data input
    # columns: date, fed_employment (thousands), real_gdp (billions 2012$)

    dates = pd.date_range('2000-Q1', '2025-Q4', freq='Q')

    # Example structure (replace with actual data)
    data = pd.DataFrame({
        'date': dates,
        'fed_emp': np.random.randn(len(dates)).cumsum() + 2200,  # ~2.2M fed workers
        'real_gdp': np.random.randn(len(dates)).cumsum() + 20000  # ~$20T GDP
    })

    # Convert to log differences
    data['log_emp'] = np.log(data['fed_emp'])
    data['log_gdp'] = np.log(data['real_gdp'])

    data['d_log_emp'] = data['log_emp'].diff()
    data['d_log_gdp'] = data['log_gdp'].diff()

    return data


# ============================================================================
# 2. STATIONARITY TESTING
# ============================================================================

def test_stationarity(series, name):
    '''ADF test for unit roots'''

    result = adfuller(series.dropna(), autolag='AIC')

    print(f"\nADF Test Results for {name}")
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"P-value: {result[1]:.4f}")
    print(f"Critical Values:")
    for key, value in result[4].items():
        print(f"  {key}: {value:.3f}")

    if result[1] < 0.05:
        print(f"✓ {name} is STATIONARY (reject H0)")
        return True
    else:
        print(f"✗ {name} is NON-STATIONARY (fail to reject H0)")
        return False


# ============================================================================
# 3. LAG SELECTION
# ============================================================================

def select_lag_length(data, max_lags=4):
    '''AIC/BIC to determine optimal lags'''

    var_model = VAR(data)
    lag_results = var_model.select_lags(maxlags=max_lags)

    print("\nLag Selection Results")
    print(lag_results.summary())

    optimal_lag = lag_results.aic  # or .bic
    return optimal_lag


# ============================================================================
# 4. ESTIMATE VAR
# ============================================================================

def estimate_var(data, p_lags):
    '''Estimate reduced-form VAR(p)'''

    var_model = VAR(data)
    results = var_model.fit(p_lags, ic=None)

    print("\n" + "="*60)
    print("VAR MODEL RESULTS")
    print("="*60)
    print(results.summary())

    return results


# ============================================================================
# 5. IMPULSE RESPONSE ANALYSIS
# ============================================================================

def compute_impulse_responses(var_results, periods=16):
    '''
    Generate impulse response functions
    Uses Cholesky decomposition with order: [FedEmp, GDP]
    '''

    # Get orthogonalized impulse responses
    # Order matters: [log_emp, log_gdp]
    # This makes fed employment shock exogenous

    irf = var_results.irf(10)
    irf_plot = irf.plot(impulse='d_log_emp', response='d_log_gdp', periods=periods)

    # Extract numerical values
    irfs_numeric = irf.irfs  # Array of shape (periods, n_vars, n_shocks)
    # irfs_numeric[:, gdp_index, emp_shock_index]

    return irf, irf_plot, irfs_numeric


# ============================================================================
# 6. QUANTIFY SHUTDOWN IMPACT
# ============================================================================

def calculate_shutdown_impact(irf_results, furlough_size=750000, 
                             total_fed_emp=23000000):
    '''
    Map actual furlough to VAR shock magnitude

    Process:
    1. Calculate shock size: furlough / total employment
    2. Scale by historical std deviation of employment changes
    3. Apply to impulse response
    '''

    emp_shock_pct = furlough_size / total_fed_emp  # ~3.3%

    # Historical std dev of quarterly employment changes
    # (example: 0.5% per quarter)
    historical_std = 0.005

    shock_units = emp_shock_pct / historical_std  # Normalize to std devs

    print(f"\nShutdown Impact Calculation")
    print(f"─" * 50)
    print(f"Furloughed workers: {furlough_size:,.0f}")
    print(f"Total federal employment: {total_fed_emp:,.0f}")
    print(f"Percentage shock: {emp_shock_pct*100:.2f}%")
    print(f"Historical std dev of employment changes: {historical_std*100:.2f}%")
    print(f"Shock in std dev units: {shock_units:.2f}σ")

    # IRF(GDP to emp shock) already in semi-elasticity form
    # (% change in GDP per 1-unit shock)

    # Extract IRF for GDP response
    irf_array = irf_results.irfs  # Shape: (periods, n_vars, n_vars)
    gdp_response = irf_array[:, 1, 0]  # GDP response to emp shock (index 1, shock 0)

    # Scale by actual shock size
    gdp_impact = gdp_response * shock_units

    return {
        'emp_shock_pct': emp_shock_pct,
        'shock_units': shock_units,
        'gdp_response_irf': gdp_response,
        'gdp_impact_scaled': gdp_impact
    }


# ============================================================================
# 7. VISUALIZATION
# ============================================================================

def plot_impulse_responses(results_dict, periods=8):
    '''Plot IRF path showing GDP impact'''

    gdp_impact = results_dict['gdp_impact_scaled']

    fig, ax = plt.subplots(figsize=(10, 6))

    quarters = range(periods + 1)
    ax.plot(quarters, gdp_impact[:periods+1], marker='o', linewidth=2, 
            label='GDP Impact', color='blue')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.fill_between(quarters, gdp_impact[:periods+1], 0, alpha=0.2)

    ax.set_xlabel('Quarters After Shock')
    ax.set_ylabel('GDP Growth Impact (percentage points)')
    ax.set_title('Impulse Response: Federal Employment Shock → GDP')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    return fig


# ============================================================================
# 8. VALIDATION AGAINST CBO
# ============================================================================

def validate_against_cbo():
    '''Compare VAR results to known CBO estimates'''

    cbo_estimates = {
        '2018-2019 shutdown (35 days)': {
            'actual_q4_impact': -0.3,  # pp on Q1 2019
            'duration': 35
        },
        '2025 shutdown (43 days)': {
            'q4_impact_range': (-0.5, -1.5),
            'q1_2026_rebound': 2.2,
            'permanent_loss_billions': 11
        }
    }

    print("\n" + "="*60)
    print("VALIDATION: VAR Results vs CBO Estimates")
    print("="*60)

    for shutdown, estimates in cbo_estimates.items():
        print(f"\n{shutdown}")
        for key, val in estimates.items():
            print(f"  {key}: {val}")

    return cbo_estimates


# ============================================================================
# 9. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    print("GOVERNMENT SHUTDOWN GDP IMPACT ESTIMATION")
    print("Vector Autoregression Analysis")
    print("=" * 60)

    # Step 1: Get data
    print("\n[1/8] Loading data...")
    try:
        d_log_emp, d_log_gdp, log_emp, log_gdp = get_fred_data()
        data = pd.DataFrame({
            'd_log_emp': d_log_emp,
            'd_log_gdp': d_log_gdp
        }).dropna()
    except:
        print("FRED API unavailable, using example data...")
        data_full = create_data_manually()
        data = data_full[['d_log_emp', 'd_log_gdp']].dropna()

    print(f"Data shape: {data.shape}")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")

    # Step 2: Test stationarity
    print("\n[2/8] Testing stationarity...")
    test_stationarity(data['d_log_emp'], "Log Federal Employment Changes")
    test_stationarity(data['d_log_gdp'], "Log GDP Changes")

    # Step 3: Select lag length
    print("\n[3/8] Selecting lag length...")
    optimal_lag = select_lag_length(data, max_lags=4)
    print(f"Optimal lag selection: {optimal_lag} quarters")

    # Step 4: Estimate VAR
    print("\n[4/8] Estimating VAR model...")
    var_results = estimate_var(data, optimal_lag)

    # Step 5: Compute IRF
    print("\n[5/8] Computing impulse responses...")
    irf, irf_plot, irfs_numeric = compute_impulse_responses(var_results, periods=16)

    # Step 6: Calculate shutdown impact
    print("\n[6/8] Calculating shutdown impact...")
    impact = calculate_shutdown_impact(irf, furlough_size=750000)

    # Step 7: Plot results
    print("\n[7/8] Plotting results...")
    fig = plot_impulse_responses(impact)
    plt.show()

    # Step 8: Validate
    print("\n[8/8] Validation against CBO...")
    cbo = validate_against_cbo()

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY: Q4 2025 SHUTDOWN IMPACT")
    print("="*60)
    print(f"Q4 2025 impact:       {impact['gdp_impact_scaled'][0]:+.2f} pp")
    print(f"Q1 2026 impact:       {impact['gdp_impact_scaled'][1]:+.2f} pp")
    print(f"Q2 2026 impact:       {impact['gdp_impact_scaled'][2]:+.2f} pp")
    print("\nComparison:")
    print("  CBO Q4 2025 range:  -0.5 to -1.5 pp")
    print("  CBO Q1 2026:        +2.2 pp")
